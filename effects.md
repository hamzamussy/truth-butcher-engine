# Realistic blue effects (detail)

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
Library: `smoke_puff`, `dust_burst`, `dust_fall` (dust sifting off a top edge, `fx/dustfall.py`), `fire` (loops), `explosion` (gas solver, `fx/gas.py`), `sparks` (`fx/sparks.py`),
`glass_shatter` (generic pane) and shatters built for a specific glass (e.g. `mirror_shatter`; Blender rigid bodies,
`fx/build_fx.py`). Effects sit over the illustration, under the counter, the title and the narrator.
**Rules:** an effect lands on the exact frame of its cause (the hit, the pop, the clash) and comes from the right
place (a pop at the balloon's skin; a wall hit shakes dust off the wall's top) and never sits over a face. Size it
to the thing in the picture. Rotate a directional effect to match (`rot`: a dust burst out of a wall is rotated 90°).
**New effect or new fit = build it (rule 2):** a shatter is rendered for its own glass – pane size and aspect from
the frame, output size 1:1 with the screen so nothing is blown up blurry, e.g.
`/tmp/bvenv/bin/python fx/build_fx.py mirror_shatter --pw 2.86 --ph 2.0 --rx 1000 --ry 955 --lens 98.2 --lookz 0.975 --frames 26 --samples 24`
(~2 min per frame); gas effects `python3 fx/gas.py NAME`; sparks `python3 fx/sparks.py --res 384`. Preview any effect
with `python3 fx/sheet.py NAME out.jpg` and judge it on grey paper before it goes in.
