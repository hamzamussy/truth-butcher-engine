# Pipeline commands (detail)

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
Quiet output (v12): run long commands with `> log.txt 2>&1; tail -n 15 log.txt` or the engine's quiet mode – never
read whole render logs.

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
6b. **Sound check (mandatory on every mix and every revision – Mussy's rule)** – `sound.py` writes `sound_check.txt`
   next to the mix: every effect with its time, length, level against the other effects, its shot, and what was fixed.
   Automatically, every effect stops at the end of its own scene (nothing runs into an unrelated scene). Effects are at
   most 1.2 s long (rewinds, risers, pours and ticks have their own limits). Anything 4.5 dB louder than the usual
   effect is turned down. True doubles are dropped, and gesture rustles are kept to one per 2 s, shorter and softer.
   Whooshes are never stacked, footsteps are evened out, and piano or cello notes ring 3 s at most. Read the whole
   file and the summary line. Then check by ear that each sound matches the picture. Tell Mussy the sound check was
   done each time you deliver.
7. **QA** – `python3 /home/claude/tb/post/qa.py plan.json eframes mix.wav` → `qa/sheet_minute_NN.jpg`,
   `qa/cuts.jpg`, `qa/report.txt`. Go through section 8 completely. Fix, re-render only what changed, run QA again.
   **Three full passes minimum** (the third must find nothing). Never send work that has not passed.
8. **Deliver in one-minute parts (1080p) for review** –
   `python3 /home/claude/tb/post/parts.py review eframes mix.wav OUT/<slug> [START]`
   (optional START = seconds to drop from the front, e.g. `1.5` when Mussy asks to cut the cold open: also remove
   that stretch's sfx/tension/fx in make_plan, and tell him part times now start at the new 0:00)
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
