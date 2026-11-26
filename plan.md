# plan.json – the edit (detail)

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
