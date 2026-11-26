# QA and troubleshooting (detail)

## 8. QA before delivering (always - flawless or it doesn't go out)

Mussy wants flawless work and has said quality beats speed every time. Nothing is sent until it passes all of this.
1. **Automatic** – `post/qa.py` (section 2, step 7). Every line in `report.txt` is either fixed or explained.
1b. **Movement gate** – `post/moves.py` says NO PROBLEMS for every shot, and every `_paths.png` and `_frames.jpg` has
   been looked at action by action (section 4d). **Narrator space** – `narr/space.py plan.json` shows ≤ 12 % for every
   segment. **Effects** – each lands on its frame, from the right place, at the right size, in the icy blue.
2. **Every scene by eye** – open every `sheet_minute_NN.jpg` (one frame every 0.5 s) and `cuts.jpg`, and for each shot
   look at 6 moments across its length as full-detail crops of what matters (`post/peek.py`), never whole frames
   scaled down. Check every object's corners and every held object's grip (`docs/realism.md` section 5). Go through the eye checklist printed at
   the bottom of `report.txt`:
   - **narrator**: hat always on (it never lifts, tilts off or leaves the head); hat rope and tie swing only when he
     moves and settle; arms never behind the body while crossing it; elbows round; hands in the cuffs; lip-sync on
     every word; never cut off by the frame edge unless framed that way
   - **people**: arms and hands never through the body or head; hands reach what they touch (no patting thin air);
     feet planted (no sliding, no floating); facing the way they walk; casual clothes, no hats or coats
   - **realism (v12)**: no square-looking or flat object, screens and UI rounded, rooms laid out like real ones (TV
     faces the sofa, monitor faces the person), every held object gripped per the grip table with no gap or clipping
   - **objects**: every object complete and correct (chairs with four legs, lamps in one piece, nothing floating, cut
     or sunk into another); no prop placed where a hand or head will cover it and read wrong; vehicles face their
     direction of travel; nothing pops in or out between frames
   - **scenes**: the right place for the line; empty backgrounds have the moving scribbled pencil smoke; navy only on
     water, sweat, rain, reflections; no on-screen text except labels on objects, the counter and the outro title
   - **counter / outro**: the number box slams on the word, the blade cuts the new bar section, the strip never sits
     on key action and is gone before the outro; the title words land on his words, sit behind him, the cut is
     horizontal right-to-left, the fire is cold, both halves fall out of frame
   - **effects**: every transition and effect lands on its word; no flash of the wrong shot at a cut
3. **Sound check + sound by ear (by numbers)** – read `sound_check.txt` in full (step 6b); loudness −14 LUFS ±1, true peak ≤ −1 dBTP, no clipping; every SFX matches what is
   on screen and lands on its frame (check the cue list against `words.txt` and the sheets); nothing harsh or
   missing; tension sounds under the right moments; no music; the voice is always clear.
4. **Watch each minute at full speed** (sample frames around every action, every cut and every sound cue).
5. Fix everything found, re-render only what changed, then repeat 1–4. **Minimum three passes; the last pass must
   find nothing.**
6. Deliver as one-minute parts (section 2, step 8). In the message: what is in each minute, in plain words, and
   honestly anything that is still not perfect. Offer the 4K only after every part is approved.

### Double-check before anything is sent to Mussy (his rule, Nov 2026: "always double check before submission")

Before any picture, sheet, clip or part goes to him, look at it again as HE will – full size, not a thumbnail – and go
down this list. A thing he has to point out is a thing this list should have caught.
- Every seated person sits ON the seat: thighs on top of the cushion, knees over its front edge, nothing of the seat
  drawn over the lap (`sh.seat_layer`). Every standing person's feet are on the floor.
- Every hand that holds or touches something, in EVERY drawing of the action, cropped at 1:1: wrist in line with the
  forearm (no snap), elbow where a real one would be, fingers on the thing, nothing passing through a table, a body or a
  head. Then the whole arm from a second angle when the pose is new.
- Every object that is picked up, put down or carried: it never passes through what it rests on, never floats.
- The inspector's report says NO PROBLEMS (`WRIST`, `ELBOW`, `GRIP`, `INSIDE` included) - and the pictures still get looked at.
- After fixing anything: draw it again and look again. Never send "fixed" without having seen the fix.

## 9. Troubleshooting
- Very slow shot → it has an animated `under`/`far` or an animated set part; that is expected. Check `render.py` timings.
- Alignment failed for a line (prep prints it) → spelling/unknown words; the mouth falls back to loudness. Fix the
  text in lines.json (write numbers as words if odd) and re-run prep.
- Out of disk → delete `eframes/` of old versions and `prev_frames/`.
- A hand looks wrong → change the pose (arm angles `up`/`fore` in `narr/puppet.py` ARM table), never the hand table.

### v12.1 – things on tables (Mussy's second review)
- Every thing that lies or stands on something has a contact shadow (`rooms.contact_shadow`, added automatically by
  `Room.put`; a held thing set down gets `sh.contact(V)` / `frame(..., rests=...)`): without it a phone or cup reads
  as floating or sitting behind the table.
- Things lie flat ON the surface (a phone's bottom at the surface + 0.6 mm, never under it) and well inside the table's
  top, away from its far edge: from a low camera a thing near the far edge reads as behind the table.
- Nothing overlaps on a desk (mug on the mousepad, on the monitor's foot): map the desk's things before placing one.
- Whole-body desk check every frame (see `docs/movement.md`, second review) + hand/elbow steps sampled every 1/100 s.
