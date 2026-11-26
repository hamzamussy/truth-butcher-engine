# v12 rebuild - status (written 2026-11-16, updated 2026-11-17)

The one-time rebuild (docs/rebuild_v12.md) is BUILT and self-checked; it is **waiting for Mussy's approval of the test
sheets** (step 9). `VERSION` is deliberately not written yet. When he approves: write `VERSION` = 12 and delete this file.
If he asks for changes: change only what he names, re-make the sheets (scripts below), show him again.

Done and in this folder:
- rounded mesh helpers (scene/shapes.py: prbox, pslab, pframe, pcurl; pbox rounds by default), full props (scene/objects.py),
  screen UI (scene/ui.py)
- rooms in code (scene/rooms.py): `living`, `office` and - added because the first v12 video needs it - `bedroom`
  (bed in profile, bedside table with the phone, clock, window, door, wardrobe; rooms.duvet() for someone under the cover)
- grips (scene/grips.py, A2.man(hold=...)), the GRIP check in post/moves.py (now also: a thing picked up or put down
  never goes below the surface it rests on), tests/grip_moves.py (four moving tests)
- helpers: post/peek.py, post/handoff.py, --small in qa.py and moves.py; selftest.py covers all of it (ALL GOOD)

Fixed on 2026-11-16 while checking: TV / monitor / frames / paper / envelope / books / box corners made visibly round;
the phone's bezel ring was inside-out (beaded screen edge in close-ups) - fixed; the mug put-down test dragged the mug
through the desk - fixed, and the inspector now catches it.

Mussy's review (2026-11-16) found two things, both fixed and re-checked on 2026-11-17:
- the man looked sunk INSIDE the sofa (drawn before the seat cushions) -> `sh.seat_layer(seat, k)` for every seated person
- the hand at the ear looked snapped (wrist bent 70-78 deg, elbow up behind the head, phone swept across the face) ->
  `phone_ear` grip rebuilt (phone along the hand, wrist max 25 deg, elbow down in front, rises beside the face); the
  inspector now reports WRIST / folded ELBOW / elbow-behind-head; the pick-up starts with the hand on the desk.
Also caught in our own check: the bedroom slippers were under the sitter's feet - moved.
Mussy's second question (2026-11-17), "why is the phone and the cup not sitting on the table?", fixed the same day:
- no real contact shadow (only a faint haze) -> `rooms.contact_shadow` on every lying/standing thing; phones lay 1.6 mm
  INTO the desk -> on it; the mug and phone sat near the desk's far edge (from the low camera: behind the desk) and
  the mug overlapped the mousepad/monitor foot -> placed mid-desk, clear of other things.
- found in our own checks while fixing it: the thumb 5 cm in the desk, the cuff 1.4 cm in it, the arm 3 cm through it
  going back to the lap, a one-frame arm jump lifting the phone -> `table_thumb`, `lie_tilt`, the table as a solid
  for the fingers, the hand coming back past the desk edge, smooth elbow choices. Inspector, desk check and 1/100 s
  step check all clean.
Waiting for Mussy's approval of the redone sheets.

Not done, on purpose (see docs/shots.md "Old prebuilt sets"): the old flat sets evidence, warroom, hallway, closet (and
the old desk / living / bedroom files) keep their v11.1 soft edges. Rebuild one as a real room in scene/rooms.py when a
storyboard needs it. street3d stays in use.

Still to do for "Why You Have 500 Friends" (work/friends500/): everything after voice prep - see its HANDOFF.md.
A person lying under the duvet (hook-03, p-12) is that video's own movement work: rooms.duvet(body=1.0) exists, the
sleeper's pose under it (feet, shoes off, rolling over, bolting upright) still has to be built and tested.

Test sheets: tests/v12_sheets/. Scripts that make them: tests/v12_sheets/scripts/ (t_room.py, t_bed.py, t_obj.py, t_ui.py,
t_grip.py, gsheet2.py; they expect the engine at /home/claude/tb).
