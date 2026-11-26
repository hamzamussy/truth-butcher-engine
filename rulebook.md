# Director's rulebook (detail)

## 3. The Director's rulebook (how to make it addictive)

**Stimulating, not busy: one clear thing to look at in every moment.** Emphasis marks (strings, arrows, circles,
bursts, speed lines, the replay marker) are burgundy. **Navy is only for liquids and shine:** water and spills, sweat,
tears, rain, wet streets, reflections in glass and mirrors.

**Structure**
- **Cold open (first 1–2 s):** flash the funniest/most shocking moment from later, then a *rewind* back to the start
  (a shot that reuses later frames + `replay` effect with only the rewind part). Pause 1.5 s at t=0 for it.
- **Hook line:** narrator on screen in the first 3 s, pointing at the viewer on the first "you".
- **Reasons/points:** each new reason gets a `cleaver` transition and the points counter (`"progress"`, section 4c) on
  the word where the number is said. Keep the top-left corner free of key action while a point plays.
- **Teasers:** when the narrator teases ("number one is the one ruining you"), plan the payoff later.
- **Callback ending:** the last shot echoes the first image (same place/pose), narrator tips his hat.
- **Outro slice:** only when he says "Truth Butcher" (normally the last ~5 s): `"outro_title"` (section 4c).

**Pacing**
- Something changes every **2–3 s**: a cut, a camera move change, a narrator gesture, a snap zoom, a cut-in detail.
- A new visual idea every ~4 s; a **pattern interrupt every 20–30 s** (narrator interruption with freeze-grey,
  replay, split screen, silent stare, alone shot). Never the same trick twice in a row.
- Alternate fast montage parts with slow heavy moments.
- After the most brutal line in a section: **silent stare** (narrator alone, 1–1.5 s pause, a dark piano note and a
  slow heartbeat under it – added automatically).

**Transitions** (`"transition": {"type": ...}` on the incoming shot)
- `cleaver` – a cleaver flies through and chops the frame in two; halves fall apart (thunk). **New reason / big turn.** Max ~1 per 30 s.
- `whip` – fast blurred pan. Energy, same topic continuing.
- `tear` – the old page rips away. Time skip, "meanwhile", contrast.
- `ink` – grey ink blot floods and drains. Mood change, dream/imagination, before/after.
- `cut` – default; use for most cuts and **match cuts** (two shots with the same shape in the same spot: alarm clock → sun).
- `drawon` (shot field, 0.6–1.2 s): the shot sketches itself in. Start of the video and of each section.

**Camera** (`"cam"` keyframes; never fully still – `handheld` 2–3 px drift is on by default)
- Default: slow push 1.00 → 1.06–1.10 toward the subject over the shot.
- Pull-out (1.10 → 1.00) to reveal; drift sideways for walking shots; small roll (−1…1°) for unease.
- `snapzoom` (1.25–1.4×, hold 0.6–0.9 s) + `shake` (amp 8–14) on **impact words** (criminal, broke, never, lazy…).
- Keep zoom ≤ 1.15 except snap zooms (the picture softens beyond that at 1080p).

**Effects**
- `freeze` (+ grey 0.4–0.5): the scene stops and fades back; the narrator pops in big to comment. Interruptions.
- `replay`: rewind (0.4–0.6 s) then slow-motion (0.5×) of the bad decision, with a navy marker circle + arrow
  around the thing that matters (`mark`, can `track` a moving thing). "Watch this again."
- `split` shot: two shots side by side with a torn-paper divider – plan vs reality, you vs them, before vs after.
- Narrator **alone on paper** (`paper` shot): only for key lines (1–3 per minute), punchlines, the stare.

**Narrator** (full rules in section 7) – on screen only where the scene needs him (v11), never covering the action
and never the spotlight: his place and size come from `narr/space.py`, and he plays with the illustration. Vary size (full / half / bust / alone) and entrance
(walk, pop, slide, peek) – never the same entrance twice in a row. One gesture per idea, **on the stressed word**,
held 0.8–2 s. Point **at** the thing being talked about (`point_at`). Mannerisms: `adjust_glasses` right before a
brutal line, `mustache` when sarcastic, `hat_tip` at the outro.

**Scenes** – visual metaphors, literal and exaggerated (criminal conspiracy → an evidence board with strings;
"owes you money" → the task chases him). The pencil man acts big and clear: slumps, flings, drags his feet.
Faceless figures in simple casual clothes (short hair, plain shirt, jeans, sneakers – no hats, no long coats), no
on-screen text except handwritten labels on objects the picture alone can't explain, the counter number and the
outro title (section 4c), animation on twos, **real rounded edges and full, finished shapes on every object** (v12 – the strict
standard is `docs/realism.md`: no square-looking objects at all, screens and UI rounded too; only walls, floors,
roads and kerbs stay straight), the **clean look** (section 4b): one steady dark-burgundy outline per object, soft
smooth pencil shading, lots of white paper, far things lighter. **Straight-on view by default** (since v7.3,
`YAW3Q` = 0): every scene is a flat 2D stage seen face-on, like a storybook page, which matches the flat narrator.
Use a 30° three-quarter camera (`yaw=30`) only for the odd shot that really needs depth (looking into a corner,
a car seen at an angle, something coming towards camera). **No permanent
environment:** every video builds the places its storyboard describes – a street, a bus, an office, the inside of a
car, or nothing at all.

**Sound – NO music.** Only natural sound effects and tension sounds. `post/sound.py` uses Mussy's real recorded
library (`post/sounds/`, ~210 recordings, list in `post/sounds/index.json`): every transition, entrance, footstep,
gesture, impact, replay, counter slam and outro slice gets a real sound, a different recording each time with a slight pitch and
level change so nothing repeats identically; effects sit 10 LU under the voice. Tension layer (`"tension"` in the
plan): `drone` (low hum building under a serious stretch), `heartbeat` (slow/fast, under stares and pressure),
`note` (one dark piano / cello / string stab on a harsh truth), `riser` (peaks exactly on a reveal or chop; short or
long), `tick` (time, waiting, deadlines), `ring` (shock), `silence` (everything but the voice drops out – the
hardest-hitting tool; then the next line or hit lands in the quiet). Automatic: a short riser into every cleaver, a
dark note + slow heartbeat under every stare. `ambience` lays the place sound under a scene (city street, office,
bus, train, car, cafe, park, night room, rain) very low. Rules: tension is felt, not noticed – at most one
drone stretch per ~30 s, risers only into real reveals, a note only on the hardest lines; the meme sounds
`vine_boom` (right after a ridiculous/savage beat lands) and `bruh` ("you really did that?") at most 1–2 each per
video and never on serious lines (the engine skips extras). No `music` key unless Mussy supplies a track.
