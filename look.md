# The look (detail)

v12 note: the realism standards in `docs/realism.md` come first; this file is the drawing style underneath.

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
