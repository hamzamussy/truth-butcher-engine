# On-top graphics: counter, outro title, labels

## 4c. On-top graphics: the points counter, the outro title, labels (v8.1)

These use the narrator's own flat full-colour look (cream, red, burgundy outline) made **a bit rough** (wobbly hand-cut
edges that shift slightly on twos, a faint second pencil pass, light grain) so they read as graphics on top of the
pencil drawing, never as part of it. Shared drawing: `post/gfx.py` (`gfx.ROUGH` = 0..1 roughness).

**Points counter** (`post/progress.py`) – for any video that counts reasons/points. At each point, top-left:
1. the number box ("#3" in white Patrick Hand on **Truth Butcher blue** (46,122,255), burgundy outline – Mussy's
   choice in v11.2; the bar track is the same blue) drops in from above and **slams** down (squash, small screen shake, bits);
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
(a jar that is SAVINGS, an envelope that is RENT, a door that is BOSS), 1–2 words, caps, a few per video at most.
**Always label a phone screen shown big** with what it shows (LOW BALANCE, STORAGE FULL, AUTO TRANSFER, MESSAGES,
NEW POST – Mussy's rule). Also label places a viewer might not recognise (FAST FOOD sign on a cafe wall, SHOE SHOP
above a shop front), paper props (STATEMENT at the top of a bank statement), things being compared (REGULAR vs
PREMIUM, SALARY + YOURS under his), and line-ups (SUSPECT 1…n banners whose name plates show each name only when it
is called – no spoilers). Never
captions, titles or text floating in the air. Call it from the object's `post` so it sits on the object:
`post=lambda ink, cam: label(ink, cam, 'SAVINGS', (0, 14, -9.2), 3.2)`.

Fonts live in `ink/fonts/` (Patrick Hand – labels and the counter; Permanent Marker – the outro title; both free for
commercial/monetized use, SIL OFL).
