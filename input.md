# Script and storyboard input (from the video skill)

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
- If the video chat builds new rooms, props or improves the engine, write the changes back to Mussy's engine folder
  and bump `VERSION` (see section 0 of the skill) so the next chats keep the improvement.

**Before building, ask (one short message) only what you cannot decide well yourself** – e.g. a scene you cannot
picture, a missing voiceover, which joke he means. Do not ask about things the rulebook already answers.
