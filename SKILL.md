---
name: "truth-butcher-video"
description: "Makes a finished Truth Butcher YouTube video (pencil-sketch 3D scenes, Mussy's full-colour narrator puppet, camera moves, transitions, effects, sound) from his storyboard doc (or timestamped script with scene directions) and voiceover, using the TB Engine."
---

# Truth Butcher video engine (v11 – real movement, realistic blue effects, a narrator who shares the stage)

You turn **script + scene directions + voiceover** into a finished, addictive Truth Butcher video:
pencil/charcoal 3D scenes drawn on paper, the full-colour narrator puppet performing on top, a camera that never
sits still, butcher-themed transitions, live sketch-ins, replays, freezes, impacts, a slam-and-slash points counter,
the burning "TRUTH BUTCHER" outro slice and a full sound design. Everything is code: the **TB Engine** (`TB_Engine_v11.zip` or later, which Mussy attaches in each
chat; it carries the clean look and his real sound library – an older zip draws the old rough look and plays
code-made sounds, so ask for the latest).
If the zip is not attached, ask him to attach it (and the voiceover) before anything else.

Mussy is a solo YouTuber, not a programmer: talk in plain words, no jargon. **Ask questions before generating
anything when a creative choice is genuinely unclear** (he asked for this), then work without stopping.

**Three rules Mussy has made non-negotiable (v11):**
1. **Movement is the hardcore part of every video.** Every movement, gesture, action and tiny detail of every person
   is checked frame by frame until it is right (section 4d). Arms are where it has gone wrong most often – he has
   had to repeat this several times. Nothing ships until the movement inspector says NO PROBLEMS and you have looked
   at every frame sheet.
2. **Build from scratch, never guess.** Every video is unique. Any scene, movement, prop or effect that is not
   already in the engine (and verified) is built as its own piece first – modelled, tested on its own frame by frame,
   fixed, and only then put into the video and added to the engine. Never improvise a new movement inside a shot and
   hope; never stretch an existing effect over something it does not fit (a shatter is built for its own mirror).
3. **Realistic 3D effects in the blue accent** (section 4e): explosions, sparks, smoke, dust, shattering glass,
   fire – rare, so each one must look real.

---------------------------------------------------------------------------------------------------------------------

## 0. Setup (every new chat, about 3 minutes)

```bash
mkdir -p /home/claude && cd /home/claude && unzip -oq /mnt/user-data/uploads/TB_Engine_v7*.zip   # -> /home/claude/tb
pip install --break-system-packages -q skia-python numba pocketsphinx pygltflib scipy opencv-python-headless dataclasses-json
cd /home/claude/tb && python3 selftest.py          # renders 1 test frame + 1 narrator frame; must say ALL GOOD
```
(Find the zip with `ls /mnt/user-data/uploads` – the name may differ slightly.) Blender is only needed to build a
**new room** (section 6): `pip install --break-system-packages uv && uv venv -p 3.11 /tmp/bvenv && VIRTUAL_ENV=/tmp/bvenv uv pip install bpy numpy`.

Folders: `ink/` pencil engine + paper · `scene/` 3D scenes, sets, characters · `narr/` narrator puppet ·
`post/` voice prep, editor, sound · `render.py` · `examples/change_your_life/` the full worked example (read it!
`make_plan.py` there is the model for every plan).

---------------------------------------------------------------------------------------------------------------------

## 1. What Mussy gives you – the script format

He pastes something like this (give him this template if he asks). Anything he leaves out, **you** decide with the
Director's rulebook (section 3).

```
TITLE: 5 Reasons You're Still Broke
VOICE: (attached voiceover file)          MUSIC: auto | none | attached file          SIZE: 1080p | 4K
COLD OPEN: flash the "military general" moment first (optional)

[00:00.0] VO: You keep saying you want to change your life.
SCENE: Street, morning. A man walks past a signpost, glancing at his phone.
CAMERA: slow push toward the man                      (optional)
TRANSITION IN: cut | cleaver | whip | tear | ink      (optional)
NARRATOR: full body bottom-right, walks in; points at viewer on "YOU"; palm up on "your life"   (optional)
FX: snap zoom on "criminal" | replay of him grabbing the phone | freeze on "apparently" | split: plan vs reality (optional)
PAUSE: 1.2 s silent stare after this line            (optional)
REASON: 1                                            (optional: the number is called here - the counter slams in)
OUTRO: TRUTH BUTCHER                                 (optional: he says "Truth Butcher" - the title slams in and is sliced)

[00:02.8] VO: But your daily routine looks like a criminal conspiracy against your future.
SCENE: ...
```
Timestamps are where each line **starts in the voiceover he attached**. If he gives no timestamps, find the line
starts yourself (run `prep.py` with rough guesses, then read `prep/words.txt`, fix, re-run).

### 1b. When he pastes a storyboard (from the truth-butcher-storyboard skill)

The storyboard doc is the director's plan – **follow it exactly**; only fill gaps or fix things the engine cannot do
(say which in one line). How it maps:
- **Timestamps** are voiceover times. `lines.json` = each beat's start + VO text. The **Pauses** table →
  `pauses.json`. After `prep.py`, every time moves onto the final timeline (`prep/timemap.json`); word cues
  ("criminal" 00:06.2) → look the word up in `prep/words.txt` (final times) and use that.
- **Build List first:** new rooms → a block in `scene/build_sets2.py` (sizes in metres, side wall) + rebuild; new
  props → `pbox/pell/merge` meshes (or a set group if static); new movements → poses from the `g` actions and
  `reachR`/head controls keyed on the listed times. Render one test frame of each new room/prop and look at it.
- **Beats → `shots.py`:** one shot function per SHOT id (beats that share a SHOT id are one continuous shot); SCENE
  = staging/positions, ACTION = keyed movements and `over` marks on the exact word times, ACCENT = what gets navy.
- **Beats → `plan.json`:** CAMERA → `cam` keyframes / `snapzoom`; TRANSITION IN → `transition`; FX → `effects`
  (freeze, replay + mark, shake, split, drawon); NARRATOR → `narrator` segments/gestures/brows/look/stare; REASON →
  `progress.points` (the moment the number is said, from `words.txt`); OUTRO → `outro_title`; SFX → `sfx` entries; cold-open beats → a cold shot reusing later frames + rewind.
- The **Pacing map** and **Checklist** are your QA list – check the finished video against them.
- If the video chat builds new rooms, props or improves the engine, give Mussy an updated engine zip at the end
  (e.g. `TB_Engine_v10.zip`) so the next chats keep the improvement.

**Before building, ask (one short message) only what you cannot decide well yourself** – e.g. a scene you cannot
picture, a missing voiceover, which joke he means. Do not ask about things the rulebook already answers.

---------------------------------------------------------------------------------------------------------------------

## 2. The pipeline (commands)

Work folder per video: `/home/claude/work/<slug>/`. Every time below is on the **final timeline** (after pauses).

1. **Voice prep** – write `lines.json` (`[{"t": 0.0, "text": "..."}]`, t = line start in his voiceover) and
   `pauses.json` (`[[t_orig, seconds], ...]` silence inserted for cold open, stares, punchline beats; use multiples
   of 1/12 s). Then
   `python3 /home/claude/tb/post/prep.py VOICE.wav lines.json prep pauses.json`
   → `prep/vo_final.wav`, `prep/phones.json` (lip sync), **`prep/words.txt`** (every word with its final time –
   place every action on these), `prep/timemap.json`.
2. **Direct** – make the shot list + edit plan (section 3), write `shots.py` (section 4) and `make_plan.py` → `plan.json` (section 5).
3. **Preview** (fast, half size) – `TB_W=960 TB_H=540 python3 /home/claude/tb/render.py shots.py prev_frames` (two at
   once on different shot ids), a preview plan with `"size": [960, 540]` and frames from `prev_frames`, then edit
   (step 5) → a quick MP4 + contact sheet. Show Mussy the contact sheet / preview and get a yes before the final render
   when the video is long or he asked to see it first.
4. **Illustrations** – `python3 /home/claude/tb/render.py shots.py frames ID1 ID2 ...` – run **two processes**
   (split the shot ids) with `run_in_background`. Re-running skips finished frames. Each frame also writes a small
   `.json` with where every person and prop is on screen (the narrator's space manager uses it).
4b. **Movement gate (mandatory)** – `python3 /home/claude/tb/post/moves.py shots.py --out moves --frames frames`
   → `moves/moves_report.txt` + `<shot>_paths.png` + `<shot>_frames.jpg`. Fix every finding and look at every sheet
   (section 4d). Run it on each new shot as soon as its code is written (it needs no drawing, ~1 s per second of
   shot) – long before the final render.
4c. **Narrator space** – segments written with `"x": "auto"` are placed by
   `python3 /home/claude/tb/narr/space.py plan.json --apply` (it looks at the edited picture without him and puts
   him where he covers the least of what matters, smaller or in a tighter framing if needed). Run it again without
   `--apply` for the report: every segment must cover ≤ 12 % of what matters.
5. **Edit** – `python3 /home/claude/tb/post/edit.py plan.json eframes F0 F1` (two processes, half the frames each).
6. **Sound** – `python3 /home/claude/tb/post/sound.py plan.json mix.wav sfx.wav`
7. **QA** – `python3 /home/claude/tb/post/qa.py plan.json eframes mix.wav` → `qa/sheet_minute_NN.jpg`,
   `qa/cuts.jpg`, `qa/report.txt`. Go through section 8 completely. Fix, re-render only what changed, run QA again.
   **Three full passes minimum** (the third must find nothing). Never send work that has not passed.
8. **Deliver in one-minute parts (1080p) for review** –
   `python3 /home/claude/tb/post/parts.py review eframes mix.wav OUT/<slug>`
   → `<slug>_part01_0m00-1m00.mp4`, `part02` ... Send every part with SendUserFile, one line each saying what is in
   that minute. A video under a minute is one part. Mussy watches and reviews each minute; when he asks for changes,
   change only what he named, re-render only the shots inside the affected parts, re-QA those parts, re-send only
   those parts. Parts he approved are never touched again.
9. **Final 4K – only when Mussy says every part is approved** – re-render all shots with `TB_W=3840 TB_H=2160` (plan
   `"size": [3840, 2160]`, frames into a new folder), run the editor, a final QA pass (sheets + report), then
   `python3 /home/claude/tb/post/parts.py full eframes4k mix.wav OUT/<slug>_4K.mp4` and deliver that one file.

**Speed (1080p, 2 cores):** a shot costs ~30 s to set up + ~20 s per room redraw (3 per shot), then ~4 s per drawing
(drawings are on twos: 12 per second). The edit is ~0.7 s per frame. A 5-minute video ≈ 2–3 hours; preview ≈ 40 min.
4K (`TB_W=3840 TB_H=2160`, plan size [3840, 2160]) ≈ 3–4× longer – render 4K only after every 1080p part is approved.
Quality always comes before speed: take whatever time the checks need.
Tell Mussy the expected time when you start a long render.

---------------------------------------------------------------------------------------------------------------------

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
outro title (section 4c), animation on twos, the **clean look** (section 4b): one steady dark-burgundy outline per object, soft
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

---------------------------------------------------------------------------------------------------------------------

## 4b. The look (v10: reference realism, on the v8 pencil base)

**v10 reference realism (default; `TB_DETAIL=0` switches the new detail off)** – Mussy rejected v8/v9 as "not even
close" to his pencil street reference. What closed the gap, and what every new scene must keep:

- **Line work like the reference.** One dark-burgundy outline on *everything*, near and far (thinner with distance),
  at the reference's weight: `TB_BURG_W=1.3` (v8 used 2.0 – thicker read as a cartoon; tell Mussy this is one switch if
  he wants it heavier). The line swells a little on the side away from the light. For moving things (people, cars,
  props: `strong=True`, the default for `items`) the lines *inside* the figure that are real overlaps or part borders
  – an arm in front of the body, a jacket edge, a window frame – are drawn in the same burgundy; folds, seams and
  texture stay thin graphite. Style key `fine=True` keeps a part's borders thin graphite (wheel spokes, lamps).
- **People are drawn as clothed people, not smooth dummies.** `A2.man(...)` now returns a mesh that carries its
  own detail (`draw3d.MeshV`): the figure model's detail maps give the collar, cuffs, pocket and seam lines, trouser
  creases and shoe stitching (`detail.normal_detail`); `detail.fold_curves` adds hand-drawn cloth folds that are
  built in 3D on the limb – a fan of strokes out of the inside of every bent elbow and knee (more as it bends),
  stacking wrinkles and a turn-up above the shoes, pull lines at hips and shoulders, sleeve cuffs; form hatching sits
  on the cloth's shadow side; hair is combed strokes with an open highlight; ears are drawn (faces stay blank);
  shoes have soles; the old couple have grey hair; every variant has a real hairline. All of it rides with the body,
  so nothing swims between drawings. Nothing to do in `shots.py` – just pass `r['V']` on as before (if you merge a
  person's mesh with a prop, the detail is lost for that item: keep props as separate items).
- **A raised hand must hold the thing.** With realistic people an empty raised hand reads as a zombie reach: when a
  gesture implies an object (phone, cup, remote), add it as its own small item at `r['hands']['R']` (see the phone in
  `s1` of the example), and keep a held pose held (do not half-lower the arm for a glance – lift the eyes instead).
- **The car is a real saloon** (`scene/sedan.py`, same calls): true proportions, window frames, ten-spoke rims that
  turn, wheel housings, mirrors; `SD.detail_lines` draws door cuts, handles, lamps, grille, creases and seats behind
  the glass on the body; add `after=lambda ink, cam: SD.ground_shadow(ink, cam, x=..., z=...)` for the dark contact
  shadow. Use `style=SD.STYLE`.
- **The street is the reference's street** (`setpatch.py`): apartment blocks with window grids, parapets, stair
  heads and aerials far behind the house; a swan-neck street lamp; soft grey two-layer mountains
  (`EV.mountains`); wavy tile rows on the house roof; a slatted bench and a wire litter bin (`plathe(...)` turns any
  round prop); and `EV.paper_foreground(ink, cam)` – the torn dark-grey watercolour strip along the bottom – called
  last in `over=` for every outdoor scene.
- `pbox` boxes are now lit from the right side on every face (some faces used to come out dark).

- **Check against the reference, not against the last version:** before rendering a video, put one still of each
  new scene next to Mussy's reference and fix what falls short (people, vehicles, line weight, set detail, paper
  layers) – he judges realism by that picture.

**The v8 pencil base** (still underneath):


**v8 pencil realism (`TB_PENCIL=1`, default)** – Mussy's target is his layered-paper pencil street reference: real
graphite drawing, minus faces. On top of the clean base below, the engine now: lays every shadow and mid-tone as real
pencil hatching that builds up with darkness (hatch → denser hatch → cross-hatch), with much stronger values; draws
inner lines in graphite; keeps the burgundy outline (weight: `TB_BURG_W`, see v10 above);
adds a faint second pencil pass along outlines; gives people real value contrast (dark hair, mid jeans, light top);
draws a grey pencil sky with a torn white paper strip (`EV.sky`), and `EV.torn_edge(ink, xs, ys, ...)` lays a torn
paper strip along any screen line (use it along pavements, kerbs, horizons, tabletops – the layered-paper look).
Fixed props (`scene/setpatch.py`, already applied to the set files): real chairs everywhere, desk lamps in one
piece, snake-plant leaves, hanging coats shaped like coats, a leafy clump tree crown on the street.
Empty backgrounds (`bg='strokes'`) are scribbled, softly blurred pencil that sways side to side like smoke.

### The clean base (since v7)

The engine draws the clean look by default (`TB_CLEAN=1`; `TB_CLEAN=0` brings back the old rough look – never use
it unless Mussy asks). What it does by itself: one steady burgundy outline hugging each object, lighter burgundy-brown
inner lines, smooth soft graphite (no hatching, no scribbles, no smudges), no frame-to-frame flicker, straight lines
stay straight, plain paper sky with soft light mountains, people in casual wear, glass with a faint navy tint and
two light reflection streaks (style key `refl=True`; set for set glass and `SD.STYLE` for the car).

What you control:
- **Shots with no environment** (only a person, an object, or the narrator alone): pass `bg='strokes'` to
  `Shot.frame(...)` – scribbled, slightly blurred pencil smoke fills the frame behind everything and sways side to
  side like a wave of smoke, always changing shape, on twos (options as a dict, e.g.
  `bg=dict(speed=0.8, sway=1.2, density=1.2, darkness=0.8)`; `clear=0.4` keeps the middle lighter). A shot like this can use `Shot('mug', cam, {}, [])` (empty set) and put its
  objects in `items`. `paper` shots in the plan get the same strokes automatically.
- **Liquids:** `ink.wash(poly, dx=0, dy=0, alpha=0.75, tag=...)` = clean navy water (smooth edge, lighter middle,
  thin darker rim) – draw it in `under` so the objects sit on top; `ink.drop(x, y, vx, vy, r)` = drops and sweat; for a
  shine, lighten a thin curved streak inside the water (see `examples/clean_tests/object_clean.py`).
- **Plain parts:** style key `plain=True` on a part draws only its real overlaps, no seams or folds (used for shirts).
- Ground lines: give the ground `depth_jump` 8–10 and `minlen` 20+ so paving lines stay whole.
- Worked clean examples: `examples/clean_tests/street_clean.py` (side-view street, the look Mussy approved),
  `object_clean.py` (object only + navy spill + strokes), `clip.py` (narrator alone on strokes).

## 4c. On-top graphics: the points counter, the outro title, labels (v8.1)

These use the narrator's own flat full-colour look (cream, red, burgundy outline) made **a bit rough** (wobbly hand-cut
edges that shift slightly on twos, a faint second pencil pass, light grain) so they read as graphics on top of the
pencil drawing, never as part of it. Shared drawing: `post/gfx.py` (`gfx.ROUGH` = 0..1 roughness).

**Points counter** (`post/progress.py`) – for any video that counts reasons/points. At each point, top-left:
1. the number box ("#3", Patrick Hand, red) drops in from above and **slams** down (squash, small screen shake, bits);
2. the big progress bar slides out of the box (one section per point);
3. a blade **slashes down through the new section** – it splits for a moment and lands filled red (shing + chop);
4. ~2 s later the box disappears and the bar shrinks into a small strip resting in the top-left corner.
```jsonc
"progress": {"total": 7, "points": [21.6, 58.3, 97.0, ...],   // when each number is SAID (words.txt)
             "hide": [[t0, t1]], "end": 312.4}                   // optional: extra no-strip stretches; when it leaves
```
Automatic: hidden before the first point and during the narrator's full-screen close-ups (`alone_*` segments); the
narrator is always drawn **on top** of it; after the last point the strip flashes full and leaves, always before the
outro title. Sounds (whoosh, punch + thud, shing, chop) are added by `sound.py`. Points must be ≥ 3.2 s apart. Don't put
a point inside a narrator close-up. (The old `"counter"` chopping block still works for old plans; don't use it.)

**Outro title** (`post/title.py`) – only when he actually says "Truth Butcher":
1. "TRUTH" and "BUTCHER" each slam in on the word (caps, Permanent Marker, burgundy fill, black outline), **behind
   the narrator** – he stands in front of his own name like a movie poster;
2. a big cleaver slices **horizontally, right to left**, straight through the middle of the letters;
3. both halves burst into **cold fire** (blue flames, icy white cores, charred letters with glowing cracks, smoke,
   embers) and burn for ~0.45 s;
4. then they drop out of the frame fast, like they lost their seat – the bottom half first, the top half right after.
```jsonc
"outro_title": {"truth": 312.2, "butcher": 312.5,   // when each word is said (words.txt)
                "slash": 313.0,                      // optional: when the blade goes through (default butcher + 0.5)
                "fire": "cold"}                      // "cold" (default) | "hot" (orange) | "none"
```
Sounds: a slam per word; whoosh, shing, chop, a made-in-code fire burst (ignition, roar, crackle), the drop.
Put a narrator `hat_tip` right after the halves fall.

**Labels** (`ink/props.py: label(ink, cam, text, at, height, rotz=0, normal=(0,0,-1))`) – burgundy handwriting
(Patrick Hand) written ON an object, foreshortened with its surface. **Only** for things the picture alone can't say
(a jar that is SAVINGS, an envelope that is RENT, a door that is BOSS), 1–2 words, caps, a few per video at most. Never
captions, titles or text floating in the air. Call it from the object's `post` so it sits on the object:
`post=lambda ink, cam: label(ink, cam, 'SAVINGS', (0, 14, -9.2), 3.2)`.

Fonts live in `ink/fonts/` (Patrick Hand – labels and the counter; Permanent Marker – the outro title; both free for
commercial/monetized use, SIL OFL).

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

---------------------------------------------------------------------------------------------------------------------

## 4e. Realistic effects in the blue accent (v11)

Explosions, sparks, smoke, dust, shattering glass, fire: real 3D simulations rendered once into the effects library
(`fx/lib/<name>/f_NNN.png`, transparent), laid over the pencil picture by the editor in the **icy blue of the
cold-fire title** (navy stays for water, sweat and reflections). Emissive effects (fire, sparks, explosion) also put
a soft blue glow on the paper around them, and each effect brings its own sound automatically (smoke → soft whoosh,
dust → thud, explosion → low boom, glass → glass break, sparks → fast whoosh; `"sfx": false` to skip).

```jsonc
"fx": [{"name": "explosion", "t": 14.5, "x": 0.5, "y": 0.55, "size": 0.62,     // x/y = centre on screen (0-1), size = height / frame height
        "anchor": "center",            // or "bottom": the effect's floor line sits on y (dust on the ground, fire on a table)
        "speed": 1.0, "flip": false, "rot": 0, "alpha": 1.0,
        "loop_until": null,            // fire loops until this time
        "glow": true,
        "behind": ["man"]}]            // tags of people/props standing IN FRONT of it: hidden behind their exact silhouettes
```
Effects are drawn into the shot's picture before the camera, so they zoom, pan and snap with it. render.py saves
every person's and prop's silhouette next to each frame (`f_NNNN.mask.png` + ids in the `.json`), which is what
`"behind"` uses – shards flying out of a mirror pass behind the man standing in front of it.
Library: `smoke_puff`, `dust_burst`, `fire` (loops), `explosion` (gas solver, `fx/gas.py`), `sparks` (`fx/sparks.py`),
`glass_shatter` (generic pane) and shatters built for a specific glass (e.g. `mirror_shatter`; Blender rigid bodies,
`fx/build_fx.py`). Effects sit over the illustration, under the counter, the title and the narrator.
**Rules:** an effect lands on the exact frame of its cause (the hit, the pop, the clash) and comes from the right
place (dust from where the face meets the wall, not from the floor; a pop at the balloon's skin). Size it to the
thing in the picture. Rotate a directional effect to match (`rot`: a dust burst out of a wall is rotated 90°).
**New effect or new fit = build it (rule 2):** a shatter is rendered for its own glass – pane size and aspect from
the frame, output size 1:1 with the screen so nothing is blown up blurry, e.g.
`/tmp/bvenv/bin/python fx/build_fx.py mirror_shatter --pw 2.86 --ph 2.0 --rx 1000 --ry 955 --lens 98.2 --lookz 0.975 --frames 26 --samples 24`
(~2 min per frame); gas effects `python3 fx/gas.py NAME`; sparks `python3 fx/sparks.py --res 384`. Preview any effect
with `python3 fx/sheet.py NAME out.jpg` and judge it on grey paper before it goes in.

---------------------------------------------------------------------------------------------------------------------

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
  pictures, slippers, stand, basket, decor, lights, outside, wall, floor, ceiling] · `desk` [desk, chair, bookcase,
  shelf, plant, bin, window, curtain…] · `living` [couch, tv, tvstand, table, sidetable, lamp, shelf, plant, window…]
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

---------------------------------------------------------------------------------------------------------------------

## 5. `plan.json` – the edit (write it with a small `make_plan.py`, see the example)

```jsonc
{
 "size": [1920, 1080], "duration": 41.17,              // final length (prep/timemap.json duration_final)
 "vo_final": "prep/vo_final.wav", "phones": "prep/phones.json",
 // no "music" key: no music (only if Mussy gives a track: "music": "path/to/track.wav")
 "tension": [{"type": "drone", "t0": 2.5, "t1": 8.9, "level": 0.8},          // kind: drone_low | drone_tense
             {"type": "silence", "t0": 8.55, "t1": 8.98},
             {"type": "tick", "t0": 10.6, "t1": 13.4},                      // "fast": true for running out of time
             {"type": "riser", "t": 29.65, "len": "long"},                    // t = the moment it peaks
             {"type": "note", "t": 33.6, "kind": "piano"},                     // piano | cello | stab
             {"type": "heartbeat", "t0": 40.0, "t1": 44.0, "speed": "fast"}, {"type": "ring", "t": 50.2}],
 "ambience": [{"kind": "city_street", "t0": 1.5, "t1": 4.25}],             // place sound under a scene
 // "auto_tension": false to switch off the automatic riser-into-cleaver and stare note/heartbeat
 "progress": {"total": 3, "points": [21.6, 24.0, 26.95]},   // points counter (section 4c)
 "outro_title": {"truth": 39.2, "butcher": 39.5},             // only if he says "Truth Butcher" (section 4c)
 "sfx": [{"t": 12.1, "kind": "phone_ding", "gain": 0.8}, {"t": 10.25, "kind": "vine_boom"}],   // any name in post/sounds/index.json
 "shots": [
  {"id": "street", "type": "render", "frames": "frames/street", "t0": 1.5, "t1": 4.25,
   "drawon": 1.0, "drawon_dir": "diag",                  // diag | left | right | down | center
   "cam": [[0, 1.0, 0.5, 0.5, 0], [2.75, 1.08, 0.42, 0.55, 0]],   // [t in shot, zoom, focus x, focus y, roll°]
   "handheld": 2.5,
   "transition": {"type": "whip"},                      // into THIS shot: cut | cleaver | whip | tear | ink (+ "ink_at": [x, y]), optional "dur"
   "effects": [
     {"type": "snapzoom", "t": 6.15, "zoom": 1.32, "x": 0.56, "y": 0.46, "hold": 0.75},
     {"type": "shake", "t": 6.15, "amp": 12},
     {"type": "freeze", "t0": 17.6, "t1": 18.55, "grey": 0.5},
     {"type": "replay", "t0": 32.38, "t1": 33.6, "src0": 31.05, "src1": 32.38, "rewind": 0.42, "slow": 0.5,
      "mark": {"r": 0.06, "x": 0.5, "y": 0.5, "track": [[31.05, 0.955, 0.72], [31.95, 0.885, 0.705]]}}]},
  {"id": "stare", "type": "paper", "t0": 8.95, "t1": 10.2},                        // narrator alone: paper + animated pencil strokes ("strokes": false = bare paper)
  {"id": "vs", "type": "split", "left": "planA", "right": "realB", "t0": 50, "t1": 53}   // two shots side by side
 ],
 "narrator": { ... section 7 ... }
}
```
- Times: seconds on the final timeline; x/y are fractions of the frame (0–1). Effects use timeline times; replay
  `src0/src1` are the timeline times of the moment to replay (frames must exist in that shot's folder).
- A `render` shot shows its own frames; `src_offset` (frames) shifts which frames it shows (reuse frames from elsewhere).
- Shots must cover the whole timeline in order (each shot lasts until the next one's t0). Render each shot's frames a
  little past its t1 (render.py does) so transitions have frames.
- To find where things are in a shot (for `point_at`, `mark`, snap-zoom focus), render one frame, draw a 10×10 grid
  on it and look.

---------------------------------------------------------------------------------------------------------------------

## 6. New rooms (only if no existing set fits)

Add a block to `scene/build_sets2.py` (copy a room: `reset()`, `room(...)`, furniture with `box/cyl/sphere`,
helpers `window, door_mesh, picture, plant, bookcase, shelf, radiator, rug, books, ceiling_light, floor_lamp,
desk_lamp, mug, coat_hooks, basket, wall_clock_face`, then `export('name')`; Blender units are metres, x right,
y depth, z up). Build: `/tmp/bvenv/bin/python scene/build_sets2.py scene/sets` (rebuilds all sets, ~1 min).
Material names choose the pencil style (see `STY` in `scene/vframe.py`). Give every room a side wall (`side=`) so
the 30° view shows a corner.

---------------------------------------------------------------------------------------------------------------------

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
  zoom on the scene (he does not zoom with the picture): start him after the zoom settles.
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

---------------------------------------------------------------------------------------------------------------------

## 8. QA before delivering (always - flawless or it doesn't go out)

Mussy wants flawless work and has said quality beats speed every time. Nothing is sent until it passes all of this.
1. **Automatic** – `post/qa.py` (section 2, step 7). Every line in `report.txt` is either fixed or explained.
1b. **Movement gate** – `post/moves.py` says NO PROBLEMS for every shot, and every `_paths.png` and `_frames.jpg` has
   been looked at action by action (section 4d). **Narrator space** – `narr/space.py plan.json` shows ≤ 12 % for every
   segment. **Effects** – each lands on its frame, from the right place, at the right size, in the icy blue.
2. **Every scene by eye** – open every `sheet_minute_NN.jpg` (one frame every 0.5 s) and `cuts.jpg`, and for each shot
   render 6 frames across its length at full size and look at them closely. Go through the eye checklist printed at
   the bottom of `report.txt`:
   - **narrator**: hat always on (it never lifts, tilts off or leaves the head); hat rope and tie swing only when he
     moves and settle; arms never behind the body while crossing it; elbows round; hands in the cuffs; lip-sync on
     every word; never cut off by the frame edge unless framed that way
   - **people**: arms and hands never through the body or head; hands reach what they touch (no patting thin air);
     feet planted (no sliding, no floating); facing the way they walk; casual clothes, no hats or coats
   - **objects**: every object complete and correct (chairs with four legs, lamps in one piece, nothing floating, cut
     or sunk into another); no prop placed where a hand or head will cover it and read wrong; vehicles face their
     direction of travel; nothing pops in or out between frames
   - **scenes**: the right place for the line; empty backgrounds have the moving scribbled pencil smoke; navy only on
     water, sweat, rain, reflections; no on-screen text except labels on objects, the counter and the outro title
   - **counter / outro**: the number box slams on the word, the blade cuts the new bar section, the strip never sits
     on key action and is gone before the outro; the title words land on his words, sit behind him, the cut is
     horizontal right-to-left, the fire is cold, both halves fall out of frame
   - **effects**: every transition and effect lands on its word; no flash of the wrong shot at a cut
3. **Sound by ear (by numbers)** – loudness −14 LUFS ±1, true peak ≤ −1 dBTP, no clipping; every SFX matches what is
   on screen and lands on its frame (check the cue list against `words.txt` and the sheets); nothing harsh or
   missing; tension sounds under the right moments; no music; the voice is always clear.
4. **Watch each minute at full speed** (sample frames around every action, every cut and every sound cue).
5. Fix everything found, re-render only what changed, then repeat 1–4. **Minimum three passes; the last pass must
   find nothing.**
6. Deliver as one-minute parts (section 2, step 8). In the message: what is in each minute, in plain words, and
   honestly anything that is still not perfect. Offer the 4K only after every part is approved.

## 9. Troubleshooting
- Very slow shot → it has an animated `under`/`far` or an animated set part; that is expected. Check `render.py` timings.
- Alignment failed for a line (prep prints it) → spelling/unknown words; the mouth falls back to loudness. Fix the
  text in lines.json (write numbers as words if odd) and re-run prep.
- Out of disk → delete `eframes/` of old versions and `prev_frames/`.
- A hand looks wrong → change the pose (arm angles `up`/`fore` in `narr/puppet.py` ARM table), never the hand table.