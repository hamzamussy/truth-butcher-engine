# One-time engine rebuild to v12

Do this **only when the engine in Mussy's folder is older than v12** (`/home/claude/tb/VERSION` missing or below 12). It runs
once, in the first Fable video chat after the v12 skill, before any video work. When it's approved and written back
to Mussy's engine folder with `VERSION` = 12, every later chat skips it.

Tell Mussy in one line at the start: "Your engine is v11, so I'm doing the one-time v12 rebuild first (realistic
office and living room, rounded objects, real hand grips, usage helpers). I'll show you test pictures to approve
before the video." Expect it to take a few hours; quality first.

Work through the steps in order. Each step ends with its own test render and check. Never put anything into the
video before Mussy approves the test sheet (step 9).

## 1. Backup, docs and version

- **Backup first:** save `backups/TB_Engine_v11_<date>.zip` into Mussy's engine folder before changing anything.
- `docs/` should already be in his folder (put there when the skills were updated). If it's missing, ask him to
  attach `TB_Docs_v12.zip` and unzip it into `tb/`.
- Write `tb/VERSION` containing `12` at the very end of this rebuild (not before), so a failed rebuild is redone next
  time. Write finished pieces back to his folder as you go (section 0 of the skill), but `VERSION` last.

## 2. Rounded, full objects everywhere (docs/realism.md sections 1–2)

- **Mesh helpers:** make `pbox` round every edge by default with a real radius parameter (`r=` in cm, default by
  size per the radius guide) and add `prbox` (rounded box with separate corner and edge radii), `pslab` (thin rounded
  slab with thickness, for paper, cards, phones), `pframe` (moulded picture frame with mat and glass), and
  `pcurl` (paper with a soft curl). Old calls must keep working and come out rounded.
- **Rebuild the device and paper props as full objects:** phone (body, bezel, screen, buttons, camera bump), laptop,
  monitor on a stand, TV (55" slim, on a unit and wall-mounted), tablet, remote, keyboard, mouse, books, picture frames,
  mug, glass, paper sheet, envelope, cheque, card, banknote, box with tape. Each gets one test render at 3/4 and
  front, checked corner by corner.
- **Screen UI library** (2D, drawn on the screen's surface in 3D so it foreshortens): status bar, home bar, contact list
  rows with circular avatars, profile card, message thread with pill bubbles and tails, notification card, call
  screen (avatar circle, round buttons), feed post card with rounded corners, keyboard, video-call grid of rounded
  tiles. Everything clipped to the screen's rounded shape.
- **Sweep the existing sets and props:** every set group (bedroom, evidence, warroom, hallway, closet, street props,
  vehicles) and every prop in `scene/` – find square-looking or flat objects and give them real bevels, thickness and
  parts. Make a before/after sheet.
- 2D icons (`props.icon`) get rounded corners and full shapes too.

## 3. The new living room (`living`, replaces the old one)

Build to `docs/realism.md` section 3. Size 5.5 m wide × 4.5 m deep × 2.7 m high. TV (55") on a low TV unit against
the back wall, centre at x 2.75 m, facing the camera. Sofa (three-seat, 2.1 m wide, cushions, arms, legs) 2.6 m in
front of the TV with its back to the camera, turned 18°, set left of centre so the TV is clear in Setup A. Coffee table
(rounded corners) between them, rug, side table with a lamp, floor plant, window with curtains on the left wall,
shelf with books and a framed photo on the back wall, wall clock. Separate groups for anything that animates (TV
screen, lamp, curtains).
Tests: Setup A (behind the sofa, man seated, TV fully visible beside his head), Setup B (reverse, man seated facing
the camera), TV cut-in.

## 4. The new office (`office`, replaces the old side-facing `desk` room)

Size 5 m wide × 4 m deep × 2.7 m high. Desk (1.6 × 0.8 m, 75 cm high, rounded top edge, drawers on one side) across the
frame, 1.6 m from the back wall. Office chair (five-star base with wheels, armrests, high back) behind it. Monitor on a
stand angled 25° toward the chair, keyboard, mouse on a pad, desk lamp, mug, phone, papers, pen pot. Back wall:
bookcase or cabinet with folders and books, framed picture, plant, window with blinds (navy shine on the glass).
Tests: Setup A (front, man seated facing camera), Setup B (over the shoulder, screen visible), monitor cut-in.
Keep the old `desk` set loadable under its old name for old plans, but every new storyboard uses `office`.

## 5. Hands that hold (docs/realism.md section 4)

- **Grip attachment:** `A2.man(..., hold=dict(R=('phone', obj), L=...))` (or the closest clean design) places an object
  at the hand's grip point with the hand's rotation every frame, and poses the fingers from a grip table entry. Objects
  can be handed from one hand to the other and set down on a surface (contact frames).
- **Grip table:** every row of the grip library in `docs/realism.md`, each a finger pose + the object's offset and
  rotation in the hand. Add new rows the same way.
- **Weight:** a `weight` value per held object that adds wrist/elbow bend, pulls heavy objects close to the body and
  slows the arm.
- **Inspector:** add a `GRIP` check to `post/moves.py`: the object's grip point stays within 0.5 cm of the hand every
  frame (no slide or drift); no finger goes inside the object; no visible gap between fingers and the object.
- Tests: a test sheet with each grip in the library – front and side, close-up – plus four moving tests: pick up a
  phone and raise it to the ear; type with two thumbs; carry a box across the room; set a mug down on a table.

## 6. Usage helpers (cut wasted reading, never quality)

- `post/peek.py IMAGE x0 y0 x1 y1 [--w 800] [--grid]` – saves a crop of any frame or sheet at full detail, at most
  800 px wide, optional 10×10 grid. Use it for every close look instead of opening full frames.
- QA sheets: `qa.py` and `moves.py` get a `--small` option (sheets at 960 px wide, about a quarter of the reading) and
  print a one-line verdict per shot first, so text is read before any picture.
- Quiet logs: `render.py`, `edit.py` and `sound.py` print one progress line per shot and a final summary, with the
  full log in a file.
- `post/handoff.py <workdir>` – writes `HANDOFF.md` (what is done, what's next, approved parts, decisions, file list)
  and gathers the small files needed to continue in a new chat (code, plan, timing, `lines.json`, `pauses.json`, prep
  outputs – not frames) so they can be written to Mussy's folder under `work/<slug>/`.

## 7. Selftest

Extend `selftest.py`: one frame of each new room (both setups), the phone grip close-up, a UI screen, and the
`GRIP` check on the four moving tests. It must say ALL GOOD.

## 8. Check it yourself first

For every test: the realism questions in `docs/realism.md` section 5, the movement inspector (NO PROBLEMS), and a
look at every corner and every hand with `peek.py`. Fix and re-render until nothing is left.

## 9. Mussy approves

Send one test sheet (or a few): the living room (Setup A, Setup B, TV cut-in), the office (Setup A, Setup B, monitor
cut-in), the device and prop sheet, the UI screens, the grip sheet, and short MP4s of the four moving grip tests. Ask
him to approve or say what to change. Change only what he names and show him again.

## 10. Save

Write every changed and new file back to his engine folder, then `VERSION` = `12`. Tell him: "Your TB_Engine folder
is now v12 – the rebuild won't run again. Keep connecting the same folder." Then start the video.
