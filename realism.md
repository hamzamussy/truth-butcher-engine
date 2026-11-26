# Realism standard (v12) – Mussy's rules from Nov 2026

From v12 on, the video stage runs on Fable and **realism has no budget limit**: take whatever time, effort and
render time it needs. Nothing is simplified to save effort. If something can't be made realistic, say so to Mussy
before working around it.

The look stays the Truth Butcher look (pencil, burgundy outline, paper, navy only for liquids and shine). What
changes is how *real* the things inside it are: their shapes, their proportions, how rooms are laid out and how people
handle objects.

## 1. No rectangular or square-looking objects

Mussy's words: "NO RECTANGULAR OR SQUARE LOOKING! Everything must look full, finished and realistic."

- **Every object has real, visible rounded edges and corners** – in 3D (meshes) and in 2D (screen contents, icons,
  cards, bubbles). No sharp 90° corner anywhere on an object, and no flat slab with no thickness.
- **Architecture is the only exception:** walls, floors, ceilings, roads, kerbs and door and window openings in a wall
  stay straight. Furniture, doors themselves, frames, appliances, devices, paper and boxes are objects and get rounded.
- **Full and finished:** every object has thickness, a real profile and the small parts a real one has. A phone has a
  rounded body, a screen set in a thin even bezel, side buttons and a camera bump. A picture frame has a moulded
  profile, a mat and glass with a navy shine. A TV has a slim bezel, a stand or wall bracket and a dark glossy screen. A
  sofa has cushions, arms, seams and legs. A mug has a handle, a rim and a base ring. A box has bevelled edges and a
  tape seam.
- **Paper** (statements, cheques, letters, calendars, notes) is never a perfect rectangle: slightly rounded corners,
  real thickness, a soft curl or bend, and a contact shadow where it lies.
  (v12.1: every lying or standing thing gets a real contact shadow – a dark core where it touches and a soft spread
  away from the light – and sits well inside the table's top, never near its far edge.)
- **Real proportions** (cm): phone 7.5 × 16 × 0.8, corner radius ~1.2; laptop 31 × 22 closed, screen 14" (31 × 19);
  TV 55" = 123 × 71 (centre ~100 above the floor); sofa seat 45 high, 90 deep; dining or office desk 75 high; office
  chair seat 45–50; door 90 × 205; mug 8 wide × 9.5 high; A4 paper 21 × 29.7; cheque 20 × 9; banknote 15 × 7;
  credit card 8.6 × 5.4 (corner radius 0.3).
- **Corner radius guide:** devices ~8% of their short side; furniture edges 1–3 cm (a soft bevel, not a pillow);
  frames 0.5–1 cm; paper 0.2–0.4 cm; 2D UI cards and bubbles ~12% of their height; bubbles have a small tail.

## 2. Screens and what's on them

- A screen's content sits **inside** the screen's own rounded shape (same corner radius as the glass, minus the
  bezel), never a hard rectangle pasted on.
- UI pieces are rounded: message bubbles (pill-rounded, with tails, left/right by sender), notification cards, buttons
  (pills or circles), profile photos (circles), list rows (separated by thin lines, rounded cards for groups), the
  status bar (time, signal, battery) at the top and the home bar at the bottom.
- Content is scribbles and icons, not readable words – except the short burgundy label Mussy's label rule allows
  (see `docs/graphics.md`).
- A screen seen at an angle is foreshortened with the device, has a faint navy reflection streak, and gets darker or
  washed out at steep angles like real glass.

## 3. Realistic rooms and staging

Every room is laid out the way a real one is, then the camera is placed to see the action. Never turn furniture to
face the camera just to show it.

- **People face what they use, screens face the person using them.** A TV faces the sofa, a monitor faces the person
  at the desk, a cooker faces the cook.
- **The living room (rebuilt in v12, set `living`):** the TV is on the back wall (or on a low unit against it), facing
  the camera; the sofa is in the foreground with its back to the camera, turned 15–20° and set off to one side so the
  TV is clear. Coffee table between them, rug, side table and lamp, plant, window with curtains, shelf, a picture frame
  or two.
  - *Setup A – watching:* camera behind and to one side of the sofa, looking at the TV. The person is seen from behind,
    turned slightly, and placed so the TV is fully visible beside them (never covered by their head). Use this for any
    beat about what is on the TV or the person watching it.
  - *Setup B – reverse:* camera on the TV side looking at the sofa front (TV out of frame or as a dark edge). Use this
    for beats about the person's face-on body language (arms folded, laughing, reaching).
  - *Cut-in:* the TV screen close-up for its content.
- **The office (rebuilt in v12, set `office`; replaces the old side-facing desk room):** a proper office. The desk runs
  across the frame, the person sits behind it **facing the camera** in a real office chair (five-star base, wheels,
  armrests, high back). A monitor on a stand, angled 20–30° so its back and one edge show and a sliver of glow falls on
  the person; or a laptop opened toward them. Keyboard, mouse on a pad, desk lamp, mug, phone, papers, pen pot.
  Behind them: a shelf or cabinet with folders and books, a framed picture, a plant, a window with blinds. Cut-ins show
  the screen's content.
  - *Setup A – front:* straight-on over the desk.
  - *Setup B – over the shoulder:* behind and to the side of the chair, showing the screen and the person's back and
    turned head.
- **The same thinking for every new place:** bank counters face the customer, shop shelves face the aisle, car seats
  face forward, a bed's head is against a wall. Decide where real things would be, then where the camera stands.

## 4. Hands that really hold things

Mussy's words: "how people use hands while holding something and how the something stays on the hand, like real
humans use hands for objects."

- **A held object is attached to the hand**, not floating near it: every frame its position and rotation come from the
  hand's grip point (`A2` grip attachment, built in the v12 rebuild). It moves and turns with the hand and never slides,
  pops or drifts.
- **Fingers wrap the object's real surface:** no gap between fingers and object, no finger going into it. The
  inspector's `GRIP` check measures both.
- **Weight shows:** light things (phone, pen, card) in one relaxed hand; medium things (book, mug, bag) with the wrist
  and elbow taking the load; heavy things (box, suitcase, fridge) with both hands, close to the body, knees bent,
  back straight, slower movement. Lifting has a wind-up and a settle.
- **Pick-up and put-down have real contact:** the hand reaches, the fingers open, close on the object (contact frame),
  and only then does it move. Putting down: it touches the surface first, then the fingers open and the hand leaves.
- **Grip library (use these, add new ones the same way):**

| Object | Grip |
| --- | --- |
| Phone, one hand | Lies diagonally across the palm; four fingers wrap the left edge and back; the little finger under the bottom edge; thumb free over the screen |
| Phone, typing | Both hands; phone resting on the fingers; both thumbs over the screen |
| Phone to the ear | The phone lies along the hand: fingers together up its back, thumb on its rear edge, its top third above the fingertips at the ear. Wrist almost straight; the elbow hangs down IN FRONT of the chest, the forearm rising to the ear – never the elbow up beside or behind the head |
| Mug | Index and middle fingers through the handle, thumb on top of the handle, other fingers under it |
| Glass or bottle | Whole hand round the body, thumb opposite the fingers |
| Pen | Tripod: thumb, index and middle finger near the tip; the pen rests on the web of the hand |
| Paper, sheet | Thumb on the front, fingers behind, near the top corners (two hands) or the side (one hand) |
| Book open | Spine in one palm, thumb holding the pages open; or both hands at the lower corners |
| Cup and saucer, plate | Fingers spread under it, thumb on the rim |
| Box, carton | Both hands under the bottom corners or flat on the sides, close to the chest |
| Bag or suitcase handle | Fingers hooked through, thumb over the top; arm straight at the side |
| Trolley | Both hands overhand on the bar, shoulder-width |
| Steering wheel | At 9 and 3, thumbs resting on the rim |
| Remote | Lying along the palm, thumb on the buttons |
| Umbrella or handle | A full fist round the shaft |
| Stamp | A full fist on the handle, the other hand steadying the paper |
| Keys | Pinched between thumb and the side of the index finger |
| Card or banknote | Pinched between the thumb and the side of the index finger |

## 5. How to check realism (every scene)

Before a scene goes into a video, put a still of it next to Mussy's pencil reference and ask:
1. Would a real room, object or person look like this? Proportions, thickness, corners, small parts.
2. Is any object square-looking, flat or unfinished? (Look at every corner.)
3. Is everything facing the way it would in real life, and can the camera see what matters?
4. Is every held object gripped the way the table above says, attached, with no gaps or clipping?
Fix before rendering. Use `post/peek.py` to look at crops at full detail.
