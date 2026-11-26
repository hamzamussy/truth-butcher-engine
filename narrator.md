# The narrator (detail)

## 7. The narrator (Mussy's own puppet, full colour, always on top)

Built from his Illustrator rig `TB_FINAL_RIG` (pieces in `narr/parts/`, rebuild with `narr/extract.py`).
Straw hat, round sunglasses, handlebar mustache, navy sweater, red tie, grey gloves.
**Eyes:** the full glasses = open, the small glasses = blink (swapped automatically, never drawn on top).
**Hat, rope, tie:** the hat never leaves his head (`hat_tip` only touches the brim). The hat rope and the tie hang
with real dangle physics (`direct.DANGLE`): damped pendulums pushed only by how he actually moves on screen (walks,
entrances, nods, leans) – they swing when he moves and settle when he stops, never on their own.
**Arms (v7.3 rig):** the sleeve is drawn as one clean tube shaped off the arm drawing (the shoulder is the drawing
itself), so the elbow stays round at any bend - no pinching, no cut edges. Moving between gestures, the arm picks
the most natural route (elbow fold either way, or the hand sliding straight), the shoulder never swings through
the face, a move that is cut short starts from where the arm really is, and big elbow swings shorten the forearm
slightly (it turns towards camera). Depth is automatic: an arm comes in front of the body early in a move and goes
back late, so a hand crossing the body is never hidden behind it; any arm that touches the face or hat is drawn in
front of it; an arm in front casts a soft shadow on the sweater.
**Hands:** every glove sits in the sleeve and points along the forearm; the code picks the mirrored drawing when the
arm points the other way – never fix hands by hand. Never use the middle finger.

```jsonc
"narrator": {
 "segments": [                                            // when and how big he is on screen
   {"t0": 1.7, "t1": 4.25, "shot": "full", "x": 1560, "enter": "walk_from_right", "walk_in": 0.85, "exit": "cut"}],
     // shot: full | half (waist up) | bust (head+shoulders) | alone_half | alone_bust (use on a "paper" shot) | close
     // x: centre in pixels at 1080p (or 0-1 fraction). Keep the hat inside the frame: half/bust x 360-1560.
     // enter/exit: cut | pop | slide | walk_from_left/right (walk_in s) | walk_to_left/right (walk_out s) | peek_left/right
 "gestures": [{"t": 2.4, "side": "R", "pose": "point_viewer", "hold": 0.85},
              {"t": 6.1, "pose": "point_at", "target": [0.56, 0.46], "hold": 1.5}],   // aims at that spot, picks the arm
 "look":  [[0, 0.0], [6.05, 0.55], [7.6, 0.0]],          // head turn -1 (his right/screen left) .. 1
 "tilt":  [[17.6, -5], [18.5, 0]],                        // head tilt degrees
 "brows": [[4.45, "skeptic"], [7.6, "angry"]],            // neutral | raised | angry | sad | skeptic | skeptic_l
 "brow_pops": [[2.8, 0]],                                 // quick eyebrow flash on a stressed word
 "mouth_hold": [[18.2, 18.6, "Smile"]],                   // mouth shape while silent: Smile | Surprised | M ...
 "stare": [[9.0, 10.15]]                                  // silent stare: mouth shut, angry brows, slow push, no blinks, dark note + heartbeat
}
```
Gestures (side "R" = his right arm = screen left; "L" = screen right): `stop`, `one`…`five` (counting), `crossed`
(fingers crossed), `point_out`, `point_up`, `point_down`, `point_across`, `point_viewer`, `point_at` (+target),
`thumb_up`, `offer` (palm up), `shrug` (use on both sides), `please` (both sides), `salute`, `call_me`, `wave`,
`adjust_glasses`, `mustache`, `hat_tip`. `hold` = seconds before the arm drops; omit to keep it up.
Lip sync, blinks (every 2–5 s + on entrances and head turns), breathing, talking-head nods from the voice loudness,
walk cycles and the soft drop shadow are automatic.
Rules: point at the viewer on accusing "you"s; count on lists; `offer` when explaining; `stop` on "wait/stop/hold
on"; `shrug` on "apparently/whatever"; `crossed` on false hope; `thumb_up` for sarcastic approval; `salute` for
discipline/army jokes; look toward what he points at, then back to camera for the punchline.

**v11 – he shares the stage (Mussy's rules)**
- **Only when the scene needs him.** No segment just to fill the screen; a scene that plays on its own runs without
  him. He is an overlay that never becomes the spotlight: never bigger than the action, never over what matters
  (the pizza and phone on the board, a face, a prop being talked about, a label).
- **Space is measured, not guessed:** write `"x": "auto"` and let `narr/space.py --apply` place and size him
  (section 2, step 4c). Add `"keep": [[x0, y0, x1, y1]]` boxes (0–1) to a segment for anything else that must stay
  clear. The report must show ≤ 12 % for every segment; if not, drop him from that moment or use a paper shot.
  In a full shot he is never taller than 92 % of the tallest whole person in the picture, and he keeps a margin from
  the frame edges so leaning, bending and ducking never push him out of frame. Never let a segment overlap a snap
  zoom on the scene (he does not zoom with the picture), or start during a cleaver/tear transition: start him after.
  Side-free entrances for auto segments: `"enter": "walk_in" | "peek"`, `"exit": "walk_out" | "peek"` (from/to the
  nearest edge). `"size"` (0.76–1.0) scales him.
- **He interacts with the illustration** – a humorous relationship, never just standing there: points at it, leans
  in to look, bends over it, squats to peek, flinches or ducks when something blows up, shrugs at the result. Give
  the segment a `"focus": [x, y]` (the thing he plays with) and use the *toward* tracks, which work whichever side he
  ends up on: `bend_to` (degrees, + = bend over toward it), `lean_to`, `twist_to`, `look_to` (+ = toward). Plain
  tracks: `bend` (+ = toward screen right), `squat` (0–1, knees out, body lowers, feet planted – use a "full" shot),
  `lean`, `twist`. Format `[[t, value], ...]`. A `point_at` automatically twists his body toward the target.
- **2D fake-3D body turn:** when he looks or points to a side his torso turns with the head (chest narrows, tie
  slides, shoulders shift) and the legs follow – automatic from `look`/`look_to`/`twist`.
- **Hat rope physics:** the rope is a real hanging chain (gravity always straight down on screen) – it swings when
  he moves, falls to the low side when he leans or bends, drapes over his chest, and settles when he stops.
- **Behind things:** `"behind": [[x0, y0, x1, y1]]` on a segment keeps the picture on top of him inside those boxes
  (he stands behind a desk, a sofa, a doorway). Otherwise he is always drawn on top.
