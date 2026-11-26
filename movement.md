# Movement – the hardcore part (detail)

v12 note: hands holding objects follow `docs/realism.md` section 4 (grips) on top of this.

## 4d. Movement – the hardcore part (v11)

Why people's movement goes wrong: a figure is ~60 joints, and a pose that looks right from the camera can still have
an elbow pointing forward, a hand inside the belly or a foot sliding – invisible in one still, obvious in motion.
The fix is measuring, not eyeballing: real recorded movement where possible, natural timing everywhere, and a
frame-by-frame inspector that is the hardest gate in the pipeline.

**Where movement comes from (best first)**
- **Real recorded human movement (mocap)** – `A2.man('mc:18_10:3.0:12.0', t, x, z, ...)` plays seconds 3–12 of CMU
  recording 18_10 on our figure (options `:loop`, `:travel`, `:mirror`); named, verified clips: `A2.man('mc:argue', ...)`
  (`scene/mocap.py` `CLIPS`). Recordings in `scene/mocap/*.bvh` (13_02, 13_04, 13_29, 15_06, 17_01, 18_03, 18_08,
  18_09, 18_10, 22_12, 22_21, 33_01, 69_70, 79_36, 79_71); `mocap.fetch(['NN_NN'])` gets more from the free CMU
  library (git, not the API). The engine grounds the feet every frame and pushes recorded arms clear of our wider
  body. When a clip works, add it to `CLIPS` with a one-line note – that is how the library grows.
- **Keyed gestures** (`g=dict(...)`, section 4) for staged actions, timed with **`A2.move_w(t, t0, t1, overshoot=0.08,
  antic=0.0)`** – slow start, fast middle, a small overshoot that settles (optional wind-up). Use it instead of
  `ease(seg(...))` for every arm move: people never move at constant speed and never stop dead.
- **Reaching:** `g['reachR'] = (target, weight, pole)` goes through the v11 arm solver (`A2.arm_ik`): the collar
  lifts, the spine helps, the hand travels on an arc, the elbow stays down and out (never forward), the wrist bends
  at most 35°.
- **Hands:** fingers are posed – `g['handR'] / g['handL']` = `relaxed | open | fist | grip | pinch | point | hold`
  or a blend `('relaxed', 'open', k)`. A hand holding something uses `grip`/`hold`/`pinch`; a hand at rest `relaxed`.
- **Walking:** `x, ph, w = A2.walk_track(t, t_go, t_stop, x0, direction=±1, speed=1.0, ramp_in=0.4, ramp_out=0.3)`
  then `A2.man('idle', t, x, z, blend=('walk', ph, w))` – speeds up, slows down, feet always match the ground.
  To end on a mark, compute the distance first (`walk_track(t_stop, ...)` gives the end x).
- **Turning on the spot** pivots about the feet (automatic for standing poses); a turn of more than ~60° needs
  stepping (`blend=('walk', phase, small weight)` during the turn) – never an instant flip.
- Never use a two-key pose clip (`sad_pose`, `sneak_pose`) as a moving cycle – blend it as a weight; it never loops.
- **Cheering / ta-da seen side-on:** both hands rise in a straight line from in front of the chest to straight up
  over the shoulders, elbows down and back (pole `(-facing*0.8, -1, ±0.25)`), fingers half open. Never reach the hands
  forward or across the head, which looks like claws. Facing the camera: a wide V. Check the one in-between drawing.
- **Sitting:** a person never sits on air – there is always a chair under them, and they walk to it and sit.

**Twos and repeating motion:** drawings are on twos, so a repeating pattern that moves (drips, coins on a belt, wheel
spokes) must move **less than half its spacing per drawing**, or it seems to run backwards. Mussy caught reversed
drips. Use fewer, slower drops or wider spacing. **Nothing floats:** street furniture, plates and cakes always sit
on something. Check every prop against the ground or the table top.

**The movement inspector – `post/moves.py` (run on every shot, every time anything moves)**
It runs each shot frame by frame without drawing and checks every person:
`INSIDE` (hand/forearm/elbow through the chest or belly) · `ELBOW` (pointing forward / bent backwards / locked) ·
`POP` (a joint jumping between frames) · `JERK` (robotic start/stop) · `SLIDE` (planted foot sliding) · `FLOAT` (feet
off the floor) · `TOUCH` (a hand that must touch something isn't there: register in the shot with
`moves.touch('label', r['hands']['R'], point, tol=6)` – every grab, push, handshake, pat).
Then it draws `<shot>_paths.png` (each hand's and the head's path, front AND side, coloured by time – any kink,
jump or path through the body shows at once) and, with `--frames`, `<shot>_frames.jpg` (every drawn frame cropped
to the people).
**The gate:** the report must say NO PROBLEMS for every shot; then look at every path sheet and every frame sheet
yourself, at every action: hands reach what they touch, arms swing naturally, shoulders don't hike, heads follow
the action, weight shifts before a step, nothing snaps. A finding is fixed in the movement, never by hiding it
(no cutting away, no covering with the narrator). Re-run until clean, then check the drawn frames again.

**New movement = build it first (rule 2).** For any action not already in the engine: model it in the test
harness `viewtest/v10/man.py` (specs separated by `|`, e.g. `python3 man.py "mc:18_10:3:12|idle"`) and `hand.py`
(fingers close-up), run the inspector on it alone, look front and side, fix, and only then put it in the shot.

**Holding things (v12) - `GRIP`**: the inspector also checks every held object every frame: the grip point within 0.5 cm
of the hand, no finger more than 0.2 cm inside it, no gap over 0.25 cm, no sliding or turning in the hand, no jump. A
pick-up is `rest` + `reach` (the hand arrives) then `closed` (the fingers close: contact) and only then does it move; a
put-down is the reverse (touch the surface, open, leave). On the way the fingers stay open and may not pass through the
thing. Patterns: `tests/grip_moves.py`. API: `docs/shots.md` section 4a.

### v12.1 – what Mussy's first review taught (the "snapped hand" at the ear)

- **Look at every drawing of a hand at full size.** The first phone-to-ear test passed the inspector and looked fine on a
  small contact strip; at full size the wrist was bent 70° and the elbow was up behind the head. A strip of 480-pixel
  tiles cannot show a hand. For every action: crop the hand region of EVERY drawing at 1:1 (`post/peek.py`, or a grid of
  crops) and look at each one; then look at the end pose from the front, the side and three-quarters.
- **The inspector now also reports** `WRIST` (bent more than 55° from the forearm – looks snapped), `ELBOW` an arm folded
  flat on itself (under 24° at the elbow) and `ELBOW` a hand at the head with the elbow up behind the shoulder, and
  `GRIP` a thing going below the surface it rests on (a mug pulled through the desk).
- **A hand at the head** (phone, drink, scratching): the wrist ends a hand's length in front of and below the ear, the
  elbow folds to about 30–35° and hangs down in front of the chest. Give the grip a `pole_b=(out, up, forward)` (the
  elbow's direction in the body's own directions; phone: `(0.25, -0.9, 0.4)`): with it `arm_ik` never chooses an elbow
  above the shoulder or behind it for a raised hand.
- **Picking something up from a desk:** the hand starts lying on the desk beside the thing (a hand coming up from the
  lap sweeps its fingers through the desk's edge), lifts about 9 cm, goes across above it, comes straight down, the
  fingers close – contact – and only then does the thing move (`tests/grip_moves.py` `pickup_ear`). Lay the thing so its
  length is in line with the forearm that takes it (a relaxed wrist; try a few angles and read the wrist's bend).
- **Putting something down:** the arm's own pose stays up until the hand has let go and come back; the thing comes in
  about 5 cm above the surface and goes straight down the last bit (`mug_down`).
- **An open hand's thumb** stays beside the palm (`open_thumb=(abd, add)` in the grip's thumb) and only comes down onto
  the thing as the hand closes – not hanging out of the palm towards it.
- **A thing going to the head rises BESIDE the face**, not across it: phone `offb=(14, -6, -2)` fading over the last half
  of the move. A forward offset (the first fix used 16 cm forward) swings the phone across the face on the way up.
  Check it by numbers too: the thing's position relative to the head every frame (never more than ~7 cm in front of
  the face while it is at face height).
- Short reaches by a grip (`short_bow=True`, set by the grip code) no longer bow 17 cm outwards past their goal.
  Gestures keep their approved arc: after any change to `arm_ik`, compare every gesture (held and half-way, standing
  and seated) against the old code - they must come out identical unless the change is meant for them.

### v12.1 – the second review ("why is the phone and the cup not sitting on the table?")

- **Nothing of a person goes into the table, ever – check it by numbers, every frame, the whole body** (not just the
  hand): every vertex inside the table top's slab (between its underside and its top, within its width and depth) is a
  fault. The first phone and cup tests had the thumb 5 cm in the desk, the cuff 1.4 cm in it, and the arm going back
  to the lap 3 cm through it – none of it visible on the contact strip.
- **A hand on a table** (`grips.py`): the table under a lying thing is a solid for the fingers (`_slab`); the thumb
  lies in towards the palm while the hand is on the table (`table_thumb`); the hand tilts as little as it must so
  palm, heel and cuff stay above the table (`lie_tilt`: phone = the wrist lifts, pivoting at the fingertips; mug = the
  wrist lifts 10° about the palm's normal, so the knuckles and little finger clear the table – a roll of the hand
  pushed the index finger 2 cm into the handle). Find such numbers with a small grid (hand height × tilt) measured at
  a CLOSED frame, then measure every frame of the move.
- **Letting go and coming back:** after letting go, the hand lifts (~8 cm), comes back towards the body past the
  table's edge (~30 cm) and only then goes down to the lap; the arm's pose eases down first and the reach is released
  last, once the hand is on the lap (releasing the reach earlier swung the hand forwards over the table again).
- **No jumps between frames:** sample a move every 1/100 s and read the biggest step of the hand and the elbow (a
  frame-to-frame jump hides between 24 fps frames). Causes found and fixed: an elbow rule that switched on at one
  height; two elbow ways scored alike (a hand at the head now solves its elbow exactly along the grip's `pole_b`);
  the target pushed out of the body in 3 cm steps (not done for a hand at the head); the arm solver chasing a target
  it could not reach (it keeps its best round); a different starting pose on the move's last frame.

