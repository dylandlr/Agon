# Agon p14 — round notes

(Rounds 1–18 notes were lost with the old cloud workspace on 2026-11-16; r18 source was
recovered verbatim from the sent build via pack/recover.js. Summary of r11–r18: ramps/pads/
caves worldgen, grass spread, emergent-default tech with staged rooms + annex + windows,
wall materials wattle/timber/stone with top-down autotiled walls + south faces, survival
economy (water store, providers, pack-eat-first, windbreak/huddle, predator fear), sea-animal
swim fixes, Tech glossary tab. Survival at tick 2500, 5 runs/seed temperate 3/5/7 ended
r17 at 6.6/8.8/10.6 of 12.)

## Round 19 — walls per RimWorld's decompiled linking code (2026-11-16)

Reference: Verse.Graphic_Linked / Graphic_LinkedCornerFiller / MaterialAtlasPool from
decompiled RimWorld (user's REA zip; mirror github.com/josh-m/RW-Decompile). Write-up in
project doc claude/research/walls-rimworld-linked-atlas.md.

Verified:
- Existing 16-sprite cardinal autotile matches RimWorld's Graphic_Linked exactly
  (bits Up=1 Right=2 Down=4 Left=8 over a 16-cell atlas).
- Corner filler added per Graphic_LinkedCornerFiller: where a diagonal neighbour links and
  both flanking cardinals link, a flat 24px patch of the material covers the corner notch
  ('wcf*' sprites + loop after the wall SCENERY loop). Verified on a synthetic 2x2 board:
  hole without patch, solid mass with. NOTE: zero 2x2 wall blocks occur in current worlds
  (5 seeds, 5000 ticks — WALLS is static at 65 and single-thickness everywhere), so this is
  future-proofing for larger shared-corner compounds, not a visible change today.
- doorParts rework: door now lives in the wall band (ink band y7..41 flush with wall
  outline). Closed: planked leaf, lit south face strip, knob. Open: two retracted stubs the
  leaf slides into (RimWorld doors retract the same way). Both axes. Verified on the board
  and in-game (seed 3 camp, tick 213): wall runs no longer break at doors.
- Error sweep: seeds 3 / 5-desert / 7-tundra / 21-sea, 1500 ticks each, zero page errors.

Not done / open:
- Interior walls still push shadow sprites (wsh) same as exterior.
- Window size unchanged.
- Larder never fills; thirst loop (colonists walk to camp with water in skin) untraced.
- Branch question settled (2026-11-17, by evidence, not assumption): colony-sim is a
  strict superset of game/p14-worldgen-forest, so there is nothing to merge. An
  exhaustive token set-difference of the two Main.dc.html files found 96 tokens
  present in worldgen-forest and absent here, every one of them accounted for:
  SVG path data and hex colours from sprite art that rounds 11-18 redrew; the
  capH-based "cap + face" wall layout that the autotile replaced; the hardcoded
  'itlm'/'wasdqe' key strings, since refactored into the remappable KB table; and
  the word "plantains" in one flora note, restored in this commit. Zero feature
  identifiers and zero system names — nothing from that branch's headline work
  (camp spring, passable forest, thirst fixes, tech-gated camp, soil model) is
  missing; those markers all appear MORE here (spring 14 -> 21, soil 23 -> 42).
  The earlier "merge round pending" note was wrong. colony-sim is canonical.


## Round 20 — hearth light, camp dirt (2026-11-17)

Verified:
- **Hearth light no longer outlives the hearth.** The night-darkness overlay's mask
  punched its lit circles at the hearth position unconditionally, so with the fire
  gone (`CAMPON.fire` false) a bright pool stayed where the hearth had been. The
  fire sprite and its glow rings were already gated; the mask was not. Now the
  hearth hole and the shadows it casts are built only when the fire exists, which
  also skips most of the light-mask work when it doesn't. Measured at night, seed 3:
  fire on -> 4 mask circles, fire gone -> 0, night overlay still drawn in both.
- **The camp is no longer a permanent dirt scar.** Worldgen ran the terrain decision
  only for tiles outside the camp (`if (!inCamp(x,y)) {...}`), so every camp tile
  fell through to the `let t = 0` default and became soil. Grass could only creep
  back in from the perimeter: measured at seed 3, 174 of 174 camp cells were soil at
  spawn and still 140 after 8 in-game years, about four tiles reclaimed a year.
  Camp tiles now take the same coverage-model terrain as the rest of the map
  (`b > GTH ? grass : soil`), with forest excluded since trees would block building.
  Seed 3 goes 174 -> 4 soil at spawn and reaches 0 by year 8.
  Checked with real biome switching via `setWorld` (an earlier run that passed
  `AGON_P.biome` silently stayed temperate and produced identical numbers for every
  biome — the result is read from component state, not AGON_P): temperate 201 grass
  / 10 soil, desert 210 soil / 0 grass, tundra 221 soil, savanna 197 soil / 5 grass,
  jungle 159 grass, taiga 205 grass. Zero unbuildable camp tiles in any of them.

Not done, carried forward:
- **Rock and mountain textures need work.** Not started this round.
- **Unity port: pathfinding and the job system.** Pawns in the Unity build have
  needs but no way to act on them; that is the next system, then worldgen.
- Interior walls still push shadow sprites (`wsh`) the same as exterior ones.
- Window size unchanged.
- Larder never fills; the thirst loop (colonists walking to camp with water already
  in the skin) is still untraced.


## Round 21 — mute button, colony migration (2026-11-17)

Verified:
- **Mute button.** The audio system already had an `aOn` switch, but only inside the
  Volume settings. There is now a button beside the speed controls that toggles the
  same pref, so the settings panel and the button always agree. It starts the audio
  context on unmute, since browsers only allow that from a gesture. Measured through
  the real WebAudio graph: master gain 0.603 -> 0.003 on mute -> 0.597 on unmute,
  with the label, title and aria-pressed flipping each time.

- **The colony can now move between local areas.** This was the "agents migrating
  with no support" gap, and it was worse than missing polish: every change of local
  cell ran `setWorld`, which sets `tick: 0` and takes `agents` and `store` straight
  from the freshly generated world. Walking to the next valley silently destroyed the
  colony and handed back a different one with a reset clock. New `migrate(cell)`
  carries the living agonists, what they hold, the stores and the techs; `setWorld`
  applies them through `applyCarry` instead of the fresh world's. Left behind:
  buildings, beds and plots, because a house cannot be carried.
  - Journey cost: days scale with distance (region hops weighted x8), bounded at 30
    days. Rations are eaten on the way (about a fifth of a unit per agonist per day),
    water skins arrive empty, and hunger, thirst and energy take a hit that floors
    rather than zeroes — and never *raises* a need, so arriving cannot feed someone
    who set out starving (that was a real bug in the first cut: a colonist at sat 0
    arrived at 0.2).
  - All three `settle` buttons now route through it when a colony is alive; an empty
    world still settles outright. The button says what it will cost, e.g.
    "Move the colony here (17 agonists, 3 days walk)".
  - Measured, seed 3: local step, tick 300 -> 400, 16 agonists with their names and
    3 techs intact, food 60 -> 54, sat 1 -> 0.88. Region trek, tick 300 -> 900 (12
    days), 18 agonists, 11 techs, food 99 -> 56, sat 1 -> 0.45. A non-migrating
    `setWorld` still resets exactly as before: tick 0, different colonists, 0 techs.
  - Uncapped, a cross-planet move billed 521 days, over a year in which nothing
    simulates and every need bottoms out. Capped to 30 days: tick 900 -> 2400.
  - A refused target (open sea, or the cell already occupied) leaves `setWorld`
    unchanged, so the carry is dropped afterwards rather than leaking into whatever
    world change comes next.

Not done, carried forward:
- **RimWorld-inspired UI overhaul.** Asked for, not started. The dock is a fixed
  460px bar centred on the map; a RimWorld-style layout wants a bottom-left
  inspector, bottom-right minimap, and an architect-style build menu. Worth its own
  round and a look at reference shots first.
- **Rock and mountain textures.** Still queued, still needs direction on what is
  wrong with them.
- **Unity port: pathfinding and the job system**, then worldgen.
- Migration leaves animals, bushes and plots fresh each time; a returning colony
  finds no trace of its old camp. Ruins would be the richer behaviour.
- Interior walls still push shadow sprites (`wsh`) the same as exterior ones.
- Larder never fills; the thirst loop is still untraced.


## Round 22 — ruins, and the Unity port gets pathfinding and jobs (2026-11-17)

Verified:
- **Ruins** (see the r22 commit for the detail): a camp a colony walks away from stays
  standing, decaying over about a decade, and sits alongside a rebuild rather than
  replacing it. Returning to your own camp is a head start: measured at seed 3, 59 of
  65 walls and all 80 floors still there a year on, rebuilding to 65 and 5 doors.

- **Unity port: A\* pathfinding and the job system.** Pawns now act on their needs
  instead of merely having them.
  - `PathFinder` — eight-directional A\* with a binary heap and generation-stamped
    closed set, octile heuristic, and no corner cutting (a diagonal needs both
    flanking cells open, or pawns walk out of sealed rooms along the diagonals).
  - `PathFollower` — walks the path paying each cell's terrain cost, and recomputes
    when something blocks the way after the path was found.
  - `Job` / `JobDriver` / `JobGiver` / `JobTracker` — RimWorld's split: the job is a
    plain record, the driver carries it out over ticks as walk-then-work, the giver
    picks by which need has fallen furthest past its own threshold, and the tracker
    holds the one current job. Drivers for Eat, Drink, Sleep, Goto, Wait.
  - `ThingGrid` — beds, larder, water butt, hearth, with stock and reservation, so
    two pawns are never sent to the same bed and an empty store is skipped. Falls
    back to drinking from open water, standing on the bank.
  - `AgonGame` places those things and has a `DebugReport()` giving a line per pawn.
  - Still not compiled (no Unity, no .NET, unity.com unreachable). All 26 .cs files
    parse clean under a C# grammar, and both subsystems were re-implemented
    independently in JS and run: `tests/verify_astar.mjs` (15 checks) and
    `tests/verify_jobs.mjs` (24 checks), both green.
  - The cross-check earned its keep three times: two of my A\* fixtures were wrong
    maps rather than wrong code (one "doorway" map was in fact sealed), and the sleep
    test's loop exited while the pawn was still in bed, so its "and they get up
    afterwards" assertion would have failed in Unity. All fixed before commit.

Not done, carried forward:
- **RimWorld-inspired UI overhaul.** Still wants reference shots and a direction
  before any code: the dock is a fixed 460px centred bar, and a RimWorld layout wants
  a bottom-left inspector, bottom-right minimap and an architect-style build menu.
- **Rock and mountain textures.** Still needs a direction on what is wrong with them.
- Unity: worldgen is next, then the emergent tech and staged building.
- Unity: `JobGiver` re-offers an unreachable target every tick; a cooldown on a failed
  target would stop the retry loop.
- Interior walls still push shadow sprites (`wsh`) the same as exterior ones.
- Larder never fills in the HTML build; the thirst loop is still untraced.


## Round 23 — Unity worldgen, and a look at the rock art (2026-11-17)

Verified:
- **Unity worldgen.** `WorldGenerator` builds a map from a seed and a biome:
  elevation (fractal plus a ridge, so maps have a spine), water, ground cover, rock
  and impassable cliffs, the camp site, and scattered boulders. `Noise` is
  implemented rather than taken from `Mathf.PerlinNoise`, which Unity does not
  guarantee across platforms or versions — a world that cannot be reproduced from
  its seed cannot be debugged from a bug report. `BiomeDef` holds the six biomes as
  rows of numbers, so a new biome is a row rather than a branch in the generator.
  - The waterline is a quantile of the elevation field, not a fixed height, so a
    biome's stated water share holds on every seed. Measured within 0.02 of target
    for temperate, jungle, desert and savanna.
  - The camp is levelled and cleared but **not** stamped bare — it takes the same
    cover as the rest of the map, forest excluded. There is a test whose only job is
    to stop the HTML build's dirt-scar regression reappearing here.
  - Checked over 48 worlds (6 biomes x 8 seeds): every camp site is free of water,
    rock, forest and boulders, walkable throughout, on flat ground and inland.
  - `AgonGame` now generates its world instead of scattering placeholder terrain,
    builds the camp at the chosen site, and points the camera there.
  - Still not compiled. All 30 .cs parse clean; worldgen was re-implemented
    independently in JS and run (`tests/verify_worldgen.mjs`, 15 checks, green), as
    were the A* and job loops from round 22.

Rock textures — a look, not a fix:
- Screenshot sent (`agon-rock-terrain.png`). The rock/mountain mass reads as a flat
  brown silhouette next to boulders that are faceted and lit and look right.
- `rockTex` does exist and does emit — 1848 texture ellipses and 5 rock clip-groups
  reach the DOM. An earlier probe of mine reported zero and was simply wrong: the
  SVG is percent-encoded and the probe searched for raw tags. So the texture is
  there and too faint to read at normal zoom, rather than missing. Waiting on Dyl to
  confirm the mass in the screenshot is the thing he means before changing anything.

Not done, carried forward:
- **RimWorld-inspired UI overhaul.** Still wants reference shots.
- **Rock and mountain textures.** Diagnosis above; awaiting confirmation.
- Unity: emergent tech and staged building next, then migration and ruins.
- Unity: `JobGiver` re-offers an unreachable target every tick; a cooldown would fix it.
- Interior walls still push shadow sprites (`wsh`) the same as exterior ones.
- Larder never fills in the HTML build; the thirst loop is still untraced.


## Round 24 — the camp stops being a cookie-cutter hole in the map (2026-11-17)

Dyl: "it inserts itself on top of a local cell and it carved out parts of the
existing map and environment." Confirmed as the camp.

Verified:
- **Cause found.** `if (inCamp(x, y)) t = b > GTH ? 1 : 0;` forbade forest across the
  entire camp blob, and trees render on forest terrain — so the tree-line traced the
  camp's superellipse outline exactly. Screenshot at seed 13 jungle, tick 120, shows
  a smooth rounded clearing with a wide empty apron on every side.
- **Fix.** The clearing now follows what the colony actually builds: a distance field
  from `CAMPPTS` (the same point list `CAMPBOX` is built from, annex included), with
  clear ground kept only within `CAMPCLR` = 2.6 tiles of a structure, and the edge
  jittered by +/-1.2 tiles so it stops following a curve. Before/after at identical
  seed, tick, lighting and camera: trees now encroach from three sides and the edge
  is ragged.
- Invariant holds across six biomes: `buildTilesOnForest` is 0 everywhere, so nothing
  the colony builds ever lands on a tree. Forest inside camp is 0/4/15/3/0/0 for
  temperate3 / temperate5 / taiga9 / jungle13 / tundra7 / desert11 — trees where the
  biome has them, none where it does not.
- Survival unharmed: 11/10/7/12/11/9 alive at tick 2500 across those six; the
  four-config sweep is clean at 15-17 alive, no page errors.

A failed attempt first, recorded because the measurement is the useful part:
- I assumed the carve was the **elevation** stamp (`if (inCamp) e = CAMPE`) and built
  a feathered depth field to ease it out. Three things were wrong and each was caught
  by measuring rather than by looking:
  1. The first depth function returned 1 for all 192 camp tiles, because `CAMPBOX` is
     15x10 and the whole superellipse falls inside it (`tilesOnlyInBlob: 0`). The
     feather never ran.
  2. Rebuilt on distance-to-structure, it still returned 1 for 150 of 192, because
     the floors cover nearly the whole box. There is no yard inside the camp to
     feather across.
  3. Extending the feather outward past `inCamp` did run — and made things worse:
     against a matched baseline, earth moved went 39.9 -> 42.7, tiles touched 353 ->
     595, and the rim metric was **identical to four decimal places in all five
     worlds**, meaning the discontinuity I was chasing was never the camp's. Reverted
     the whole elevation line of work.
- Lesson for the next one of these: the complaint was visual, and one screenshot of
  the right place would have pointed at the terrain rule in a minute. I measured
  elevation for an hour first.

Not done, carried forward:
- The clearing is less cookie-cutter but its apron is still fairly wide, and the east
  edge still reads smooth on seed 13. Worth another pass if Dyl wants it tighter.
- **RimWorld-inspired UI overhaul.** Still wants reference shots.
- **Rock and mountain textures.** Diagnosis stands (texture emits but is too faint);
  awaiting confirmation the mass in the screenshot is what he meant.
- Unity: emergent tech and staged building next; worldgen there already sites the
  camp on flat ground and does not stamp it bare.
- Larder never fills; the thirst loop is still untraced.

## Round 25 — RimWorld-faithful UI (layout A)

Dyl picked layout A from the three mockups: inspector bottom-left, minimap
bottom-right, alerts down the right edge. This round moves the real HUD to match it.

Verified (measured against the live build at 1440x900):
- **The minimap is a real one, not a second one.** Before building anything I found
  the existing minimap at template line ~229 after a key collision gave it away
  (`miniDots` returned 74 markers, not the 16 mine would have, and a 2.5px dot width
  I had not written). My duplicate was deleted whole. What is new on it is
  `miniViewBox` — a white rectangle showing which part of the world the camera is
  on — and `miniGo`, click-to-look-there, both on the panel that was already there.
  Measured: box at `left: 45.65%; top: 3.85%; width: 47.44%; height: 96.15%` on seed
  7, and a click moved `panX` from -1367.42 to -1574.20.
- **The minimap is up by default.** It was `Map: { hide: true }` in `_pp`, which is
  why bottom-right was empty in the first attempt. Not an `sc-if`: the `</sc-if>`
  sitting above the panel belongs to the Agon menu button, which cost me a detour.
- **The clock and the speed controls moved into the minimap panel**, as in the mock:
  day/night bar, `Year 1 - Summer 9  23C`, weather and wind, the days-to-next-season
  bar, then play / 1x / 2x / 4x and the mute button. The panel widened 132 -> 188px
  (`mW` 114 -> 170). The speed row was *moved*, not copied: the dock keeps only its
  summary line and the rewind scrubber.
- **Alerts moved from the left column to the right edge** (`right: 16px; top: 64px`,
  right-aligned). The resource readout stays top-left, which is where RimWorld puts
  it. Checked with 2 and 3 alerts across four worlds: none overflow.
- **The inspector moved from a right-hand aside to bottom-left**
  (`left: 16px; bottom: 56px; width: 360px; max-height: 520px`), measured at
  y 324-844, clear of the taskbar at y 850 and of the minimap. It had to move: the
  alerts now occupy the right edge it used to sit on.
- **Bottom-left is now a single slot.** Inspector, Tools and Log hide each other, in
  both the click handler and the keyboard handler — the old code only paired
  Tools<->Log, and the string appears twice in the file, which is worth remembering.
- The tab row moved up 30px (`top: calc(100% - 46px)`) so it stops overlapping the
  dock strip, which it did in the first attempt.
- Sweeps clean: `tests/final3.py` 15-18 alive at tick 1500 on temperate / desert /
  tundra / sea, no page errors; `tests/mute.py` still toggles masterGain
  0.603 -> 0.003 -> 0.597 from the button's new home.

Rough:
- The dock's bounding box reads as off-screen in the geometry check (866-992 against
  a 900px viewport). That is its own `translateY(calc(100% - 34px))` park, by design,
  not a regression — noted so the next sweep does not chase it.
- The season bar and its "1 days to autumn" label are tight against each other at
  188px wide. Legible, not pretty.

Found, not fixed — Dyl's call, because it is balance and not UI:
- **Colonists are born 437 years old.** `age` is in ticks and advances correctly
  (873883 -> 874783 over 900 ticks), and the inspector's "% of lifespan" is right.
  The scale is what is wrong: `LIFE = 2000000` ticks against `YEAR = 2000` is a
  1000-year lifespan, and the adult draw is `(0.1 + r*0.4) * LIFE`, i.e. 100-500
  years. A human-scale `LIFE` would be about 150000. Changing it moves aging, death,
  fertility and the `trained` ramp, so it is not something to slip into a UI round.

Not done, carried forward:
- Layout A's colonist bar is drawn top-left in the mock; the real one is top-centre.
  Left as is — RimWorld centres its colonist bar, so the mock was the less faithful
  of the two.
- The clearing apron is still fairly wide; seed 13's east edge still reads smooth.
- **Rock and mountain textures.** Diagnosis stands; awaiting confirmation.
- Unity: emergent tech and staged building next, then migration and ruins.
- Unity `JobGiver` re-offers unreachable targets every tick.
- Interior walls still push shadow sprites; larder never fills; thirst loop untraced.

## Round 26 — rivals, caves, animals, and the beginnings of a language

Six asks in one message. Five are done, one question is answered below, and one thing I
found along the way is left for Dyl to decide.

Verified:
- **Rivals no longer start with tools the colony has to earn.** `RTECH` was a hardcoded
  `['shaping','binding','hafting','footwork']`, substituted for the colony's real tech list
  wherever a rival fought or crafted (`techs: a.fac ? RTECH : techs`). It is now the same
  starting set the colony gets — `['firecraft']` by default — and rivals still do not
  research, so that is where they stay. Confirmed in the build and at runtime.
- **The brick look on rock and cave walls is gone.** The cause was two
  `repeating-linear-gradient`s on every rock tile: horizontal lines every 9-10px over the
  whole tile and vertical ticks every 6-7px on the south face. Regular spacing in both axes
  on an unvarying grid is mortar coursing, which is exactly what it read as. Replaced with
  bedding planes that only appear on sedimentary and metamorphic rock, at an offset and
  spacing drawn per tile so neighbours never line up, and irregular fracture marks on
  igneous and granite. Checked at 3.2x zoom against a cliff face.
- **Caves lead somewhere now.** Measured before: 2-6 caves per map, largest 27 tiles, max
  depth 8-12. The passages were dying early — walker life was `max(6, target * 0.55)` — and
  the rock budget was 30% of host tiles. Now `max(16, target * 0.85)`, budget 50%, and a
  larger target. After: seed 3's largest cave went 15 -> 52 tiles and max depth 9 -> 17;
  seed 21 went to 26 deep and 140 cave tiles. Jungle is the exception and barely moved
  (31 tiles, depth 6) because that map has almost no host rock to dig into.
- **Animals are at true relative size.** The game already had `REAL`, a table of real
  head-and-body lengths in metres, but only 54 of 103 species were in it — every one of the
  49 missing was aquatic — and the conversion had two faults: a hard 11px floor that
  flattened everything under half a metre (a 0.12m vole and a 0.5m hawk both landed at
  ~14px), and raw division by the sprite-span table, which let a short-spanning sprite
  out-draw a longer animal (pika, 0.2m, drew at 19px; hawk, 0.5m, at 15px). Added the 49
  missing lengths and replaced the floor with `px = 40.5 * metres^0.55`, with the span
  divisor clamped to [0.75, 0.95]. All 103 species now have a real length, and across every
  pair of species one of which is more than 30% longer than the other, exactly one still
  draws smaller — muskox 80px against bison 79px, a one-pixel tie.
- **Signs can be read as words.** Every message already carried a `text` beside its glyphs;
  nothing surfaced it. There is now a Signs/Words button beside the sound button, and in
  Words mode the bubble reads "Tired, wants a bed" instead of three pictures.
- **The colony coins its own signs, and grammar is one of them.** This is the new system.
  The lexicon starts at five signs and five only — the ones a body can make on itself:
  empty belly, dry mouth, closed eye, wound, fright. Every other glyph is uncoined, and an
  uncoined glyph shows as a question mark, so you see that something was meant without
  knowing what. A sign is coined when two colonists are standing together, one of them
  means something the colony has no sign for, and the roll goes their way; wit and memory
  make it likelier. `arrow` is deliberately in that pool, because it is not a noun — it is
  the relation that lets two signs be put in order. Until it is coined, every compound
  message truncates to its first sign, so colonists can say "cold" but not "cold -> fire".
  Measured on seed 3: 5 signs at tick 0, 10 by tick 401 (arrow among them), 13 by 1601,
  and a plateau there — the colony coins signs for what it actually lives through, and
  never coins ones for experiences it has not had. Each coining writes a line to the log.
- **Damage numbers and stamina in the world.** `harm` now records what it took off, and the
  number rises off the victim and fades over six ticks; anything under one point is not
  drawn, so no more "-0". A stamina bar sits under each health bar, blue down to yellow
  under 50% and red under 25%. Energy was already a numbered row in the inspector.
- Sweeps clean throughout: `tests/final3.py` 11-19 alive at tick 1500 across four worlds,
  no page errors; `tests/mute.py` unchanged; the layout-A geometry check still passes.

The question Dyl asked — **why the UI is not RimWorld level yet** — is answered in the
reply, not here, but the two measurable parts are: the HUD is a set of panels that each
solve their own problem rather than one information hierarchy, and almost nothing is
clickable as a *thing* (the map, the bars and the resource rows are read-only; RimWorld's
are all entry points).

Found along the way, not fixed:
- **`setWorld` takes positional arguments** — `setWorld(size, form, biome, seed, nRivals, gp,
  cell)` — and an object argument hits `if (!SIZES[kk]) return;` and silently does nothing.
  My first cave measurement passed an object and got identical numbers for every seed and
  biome, which is what gave it away. Any future sweep must use the positional form; the
  silent return makes a wrong call look like a working one.
- **Something strips keys from the store.** I added `start0` to the store literal, confirmed
  it in source and in the build, and it never appeared in `state.store` at runtime — while
  `forced`, declared in the same object literal, did. The live store's key order
  (`...insight, bad, spoiled, lots, lk, know, forced...`) does not match the literal's
  either, so the state store is not the object that literal builds. I worked around it by
  computing the rival tech list from globals instead, and I have not explained it. Worth
  understanding before anything else is added to the store.
- **Caves still dead-end rather than descending.** This round made the passages much longer,
  but a cave is still one level: `CDEPTH` is distance from the mouth, not a floor below.
  Real "deeper" would be linked levels with their own maps. That is a feature, not a tune.
- Jungle maps have too little host rock for caves to grow; worth a biome-specific floor.
- Rivals get a flat insulation of 6 from their floors where the colony gets its wall
  material's value (wattle is 8). That is a rival *disadvantage*, not a head start, so I
  left it; say if you want it levelled too.

Carried forward: camp clearing apron width; Unity emergent tech, staged building, migration
and ruins; Unity `JobGiver` cooldown on unreachable targets; interior walls pushing shadow
sprites; larder never fills; thirst loop untraced; colonists still born 437 years old
(`LIFE = 2000000` against `YEAR = 2000`, r25).

## Round 27 — the default start has no house

Verified:
- **The default scenario is now a band with nothing built.** `SCENARIOS.community` — twelve
  settlers in a walled house with a hearth, a bench and a stocked table — was the fallback in
  five places, and it also handed over the `shelter` tech at tick 0 (`SC.house === 'full' ?
  ['shelter'] : []`). A new `band` scenario is the default: same twelve people, no walls, no
  shelter tech. `community` is still there and still selectable.
- **"No house" was deleting the blueprint, not just leaving it unbuilt.** This is the real
  find. `gen(r, house)` skips its entire room-construction block when `house === 'none'`, so
  `CAMP.W`, `CAMP.F`, `CAMP.D` and `CAMP.beds` all came out empty. `applyCamp` rebuilds the
  live `WALLS`/`FLOORS`/`BEDS` from those arrays every tick, so a band that discovered shelter
  would turn `room0` on and still have nowhere to put it — `WALLS.size` sat at exactly 15 from
  tick 1 to tick 12000, and those 15 were the rival camp's, which is what made it look static.
  The bug was already live for the `loner` and `nomads` scenarios; making no-house the default
  is what surfaced it. The blueprint is now always generated in full, and `CAMPON` alone — which
  `applyCamp` derives from discovered techs each tick — decides what is standing.
  Measured on seed 3: tick 1, twelve colonists, `campon: []`, `shelterT: null`; tick 1001, only
  `fire` on; shelter discovered at tick 1504; by tick 3001 `room0/room1/room2` are on and walls
  have gone 15 -> 65, floors 10 -> 80. The house is built rather than given.
  (I first patched `legacy()` at 1210-1214 and measured no change — that is the fallback
  generator, only reached when `gen` fails 400 times. The live one is `gen` at 1217.)
- **The store key-stripping from r26 is explained.** Line 4616 rebuilds the store every tick as
  an explicit field whitelist: `{ shelterT, water, wallMat, norms, mats, food, items, known,
  techs, insight, bad, spoiled, lots, lk, know, forced, rec, plots0, cult }`. Anything outside
  that list is dropped on the first tick, which is exactly why `start0` disappeared while
  `forced`, declared in the same object literal, survived; the whitelist's key order matches the
  runtime store's order exactly. **Adding a field to the store literal does nothing unless it is
  also added at 4616.** Worth knowing before anything else goes in there.
- `tests/final3.py` on the new default: 13-18 alive at tick 1500 across temperate, desert,
  tundra and sea, no page errors.

Measured after the fact, and it corrected me:
- **The unbuilt start is not the cause of the population collapse.** I flagged seed 3 falling to
  2 alive at tick 6000 and assumed the shelterless start did it. The band-versus-community sweep
  says otherwise. Alive at tick 12000 across four seeds and biomes:

      band       3 temperate 4   11 temperate 3   5 desert 5   7 tundra 6     mean 4.5
      community  3 temperate 9   11 temperate 7   5 desert 0   7 tundra 5     mean 5.25

  Band is marginally worse, and the only total extinction in the set is *community* on desert
  seed 5. Both scenarios fall from 12-15 at tick 2000 to about 5 by tick 6000. So there is a
  **pre-existing survival collapse that has nothing to do with the house**, and it is a larger
  problem than the scenario default. Do not tune the band's starting food to chase it; the
  walled start with a stocked table collapses the same way.
- **Shelter arrives far too late in tundra.** Time to `shelterT` for the band: desert 308,
  temperate 2412 and 2564, **tundra 8820** — still unwalled at tick 6000, in the coldest biome
  there is. Community reaches it in 716 there, so this is about discovery order under cold
  pressure, not about the blueprint. Worth fixing before the collapse above, since freezing
  without walls probably feeds it.
- `larder never fills` turns out to be about `store.food`, not a larder — the word only appears
  in scenario blurbs. `storeCapN` is at least 16, so the cap is not the blocker; the deposit
  sites are 5714 (carcass) and 5724 (berries, needs `a.inv.berries >= 3`) against consumption at
  5645. Not traced to a cause yet.

Carried forward: camp clearing apron width; Unity emergent tech, staged building, migration and
ruins; Unity `JobGiver` cooldown on unreachable targets; interior walls pushing shadow sprites;
thirst loop untraced; colonists born 437 years old (`LIFE = 2000000` against `YEAR = 2000`,
r25); jungle maps too rock-poor for caves; caves still one level rather than descending.

## Round 28 — shelter can be discovered by living, not only by crafting

This round answers the first half of Dyl's ask. The second half — placing rooms when they are
earned rather than reading extents fixed at worldgen — is scoped below and deliberately not
started, because it cannot be half-done without leaving the camp system broken.

Verified:
- **`LORE.shelter` had seven patterns and all seven were crafting.** `['craft','wood','wood']`
  and friends, `min: 2`. So every colony in every biome arrived at shelter from the workbench,
  and a band that spent a winter shivering in the open learned nothing from it. Four experiential
  patterns are added beside them:

      ['ev', 'cold', 2000]       being genuinely cold (a.temp < -0.5) and not under a roof
      ['ev', 'stormed', 1800]    rain or storm, out in it, and not under rock either
      ['ev', 'sheltered', 25]    standing inside a cave (terrain 6 or 7)
      ['ev', 'sawwall', 60]      within 3 tiles of a wall that is not the colony's own

  Each is a tick counter on `a.work`, so it is carried by the colonist and lost when they die —
  the same rule the craft signatures already follow. `sawwall` uses `!inCamp(x, y)` so that
  standing next to your own house teaches nothing, which is the whole point of that route.
- **The tundra outlier is gone and the spread is now biome-shaped.** Time to `shelterT` on the
  band start, measured over 4000 ticks:

      before:  temperate 2564 / 2412,  desert 308,   tundra 8820
      after:   tundra 192,  desert 520,  temperate 912 / 1684,  jungle 960

  Tundra now learns shelter fastest, which is what being cold all the time should teach you.
  Nothing has a page error; 6-11 colonists alive at tick 4000 across five worlds.
- Evidence accrues differently per biome, which was the point: `sheltered` fires in tundra (53)
  and jungle (84) and nowhere else; `sawwall` in temperate seed 11 (52) and tundra (20) and
  nowhere else; `cold` and `stormed` accrue everywhere.
- `tests/final3.py` 9-17 alive at tick 1500 across four worlds, no page errors.
  `tests/mute.py` unchanged.

Honest about what I could not establish:
- **I cannot say which route actually triggered any given discovery.** `ev` is summed over
  *living* colonists only, so a reading taken at tick 4000 does not describe the colony that
  existed at tick 192 — the people whose cold ticks or cave ticks tipped it may be dead by then.
  An early run of this showed exactly that trap: temperate reported `sheltered: 0, sawwall: 0`
  at tick 4000 while its `shelterT` had clearly moved when those two thresholds changed. To
  attribute a route properly, `loreHave` would have to log which patterns were satisfied at the
  moment the tech was derived. Worth doing before tuning these numbers further.
- Three tuning passes were needed and the first two were wrong in opposite directions: thresholds
  of 240/90/60/40 put shelter at tick 64 everywhere (the counters are colony-wide sums over a
  dozen people, so they reach hundreds within a few hundred ticks), and 2000/1800/120/500 left
  the cave and rival-wall routes dead at zero. The numbers committed are the third pass.

Scoped, not started — incremental floorplan (r29 if Dyl wants it):
- `applyCamp` iterates `CAMPW0`, `CAMPF0` and `CAMPK`, all built at worldgen. They are `const`
  bindings holding Sets, so their contents can be extended at runtime. `ROOMX`/`NROOM` have only
  3 and 7 readers and `state.rooms` is unused, so the slots are free.
- Design: `growRoom(committed, seed)` chooses the next room's extent at the moment it is earned,
  scored on buildability (no water, rock or cliff), flatness from `elevAt`, compactness against
  the rooms already standing, and the leeward side via `windAt`; it then adds its tiles to
  `CAMPW0`/`CAMPF0`/`CAMPK` and registers the extent. `state.rooms` persists the extents and
  `campGrp`/`applyCamp` read those instead of `ROOMX`. Room 0 stays from worldgen because it
  carries the hearth and all the furniture placement.
- **The hard part is rehydration.** The engine is rebuilt on load and on area change, so the
  runtime tiles must be reconstructed from `state.rooms` deterministically every time it comes
  up, or a reload or a migration loses rooms silently — and `campSig`'s early-return would hide
  it. That is the piece that needs a round to itself.

Carried forward: the scenario-independent population collapse (~12-15 down to about 5 by tick
6000, measured r27 — still the biggest open problem); `store.food` never accumulating; camp
clearing apron width; Unity emergent tech, staged building, migration and ruins; Unity
`JobGiver` cooldown; interior walls pushing shadow sprites; thirst loop untraced; colonists
born 437 years old (`LIFE = 2000000` against `YEAR = 2000`); jungle maps too rock-poor for
caves; caves still one level rather than descending.

## Round 29 — three real bugs fixed, one diagnosis overturned, and a large correction to my own measurements

### The correction first, because it matters more than anything else here

**`window.AGON_P` has no `seed` key and no `biome` key.** It is a bag of about fifty behaviour
flags (`hung`, `tire`, `eatFirst`, `storeCap`, `noStartFire`, ...). Passing
`{seed:21,biome:'desert'}` sets keys nothing reads, so the run is the default world every time:
`wseed 33403`, temperate, same camp, same 48 bushes. Verified by reading `state.wseed` and
`state.biome` back from six runs that should have differed — all identical.

World choice goes through `setWorld`, which is **positional**:
`setWorld(size, form, biome, seed, nRivals, gp, cell)`. That genuinely works (wseed 9076 / 5497 /
40190 / 24245 / 18239 for five worlds).

So the per-seed and per-biome structure of several earlier claims is invalid:

- **r28's headline table is void.** "Time to shelter: tundra 192, desert 520, temperate 912/1684,
  jungle 960" was five runs of one temperate world. The four new experiential routes to shelter
  are still in and still sound as a mechanism, but **the claim that the tundra outlier was fixed
  and that the spread follows the biome is unsupported** and needs re-measuring through `setWorld`.
- **r27's band-versus-community sweep** was one world sampled eight times, not four worlds twice.
  Its conclusion (the collapse is not caused by the unbuilt start) may still hold but was not
  established the way I said it was.
- **The r28/r29 analysis doc** is written as "seed 21". It is the default world. Its *within-world*
  findings stand -- the decision funnel, parley rates, who attacks, tech loss, the lexicon freeze,
  relDecay -- because none of those depend on which world it was. Its biome framing does not.

I had already caught `AGON_P.biome` doing nothing in an earlier round and then kept using
`AGON_P.seed`, assuming the seed worked even though the biome did not. It does not.

### Fixed, verified

- **Rival colonists had unseeded personalities, so no run was reproducible from its world seed.**
  `mkAgent` seeds each agent's personality generator from `500 + i * 7`, but for `i > 99` it added
  `Math.floor(Math.random() * 99999)` -- and rivals are created with ids `100 + k * 10 + j`, so
  every rival in every run got an unseeded brain. Found by fingerprinting two identical runs: they
  diverged on the **first tick**, in exactly four agents, all rivals, needs differing in the fourth
  decimal with positions identical. `mkAgent` already receives the seeded generator as `r`; it now
  uses it. Two runs are now byte-identical at 1, 5, 20, 100, 500, 1000 and 2000 ticks.
- **A stray debug global was shipping in builds.** `window.__TILLED = (window.__TILLED || 0) + 1`
  sat in the tilling path of every release build. Removed.
- **The only `Math.random()` inside the tick** was the tool-wear roll beside it; now `r()`.
- **A test-only `AGON_P.paused` flag.** The harness used to poll every 50 ms until `window.__agon`
  existed, so the game auto-advanced a load-dependent number of ticks before pausing and no two
  runs started from the same tick. Runs now start at tick 0 every time.
- **`tests/final3.py` rewritten** to select worlds through positional `setWorld`, with the trap
  documented at the top of the file. It now sweeps five genuinely different worlds: 9-12 colonists
  alive at tick 1500 across temperate, desert, tundra, jungle, no page errors.

### Diagnosis made, then overturned by its own A/B

I traced the food economy on a reproducible run and found what looked like a poverty trap. A
colonist could only bank food while holding **3+ berries** *and* standing within **1 tile** of one
of the **two** table cells *and* with goal `haul` or `wander`. Measured co-occurrence of the first
two conditions: 47 agent-ticks in 0-500, 150 in 500-1000, then **0 in 1000-2000, 0 in 2000-4000,
0 in 4000-6000** -- because as the near bushes thinned the band ranged further and agent-ticks spent
beside the table fell from 1047 to 62. Meanwhile `store.food` ran 6 -> 30 -> 33 -> 19 -> 0 and
`spoiled` froze at exactly 29 for 7000 ticks, which is what nothing-enters-storage looks like.

So I widened it: 2+ berries, within 2 tiles, and crates and the hearth counted as drop-off points.
Then I A/B'd it over five real worlds at 6000 ticks:

                 pop   deposits   food>0   meanSat   techs   extinct
      before     2.6      27      34.4%     0.402     7.6     2 of 5
      after      2.2      26      39.8%     0.386     6.4     2 of 5

**Deposits were already happening about 27 times per 6000 ticks in both arms.** The narrow window
was not the binding constraint, and the change costs satiation and techs for a small gain in the
fraction of time the store is non-empty. Reverted. The "both conditions never co-occur" measurement
was real but it was taken on one world, and it does not generalise.

What the A/B did establish, and it is worse than anything reported before: **mean population is 2.6
of a starting 12 at tick 6000, with 2 of 5 worlds extinct.** Every earlier survival figure came from
one world.

### Open, with a named hypothesis

- **Determinism still breaks between tick 2200 and 2500.** Not `Math.random` and not `Date.now` --
  I trapped both across 4000 advances and neither is called once. The first thing to differ is
  ecology: animal count 52 vs 44, bush count 86 vs 79, with techs still equal. Hypothesis:
  `stepPlanetEco` runs on `tick % 100 === 0 && this._eco`, and `this._eco` is created lazily by
  `ecoFor`, which the render path also calls -- so whether it exists when the tick-0 step fires
  depends on whether a frame rendered first, which is wall-clock dependent. A one-step offset in a
  planet ecology would surface exactly this way, thousands of ticks later. Worth confirming by
  forcing `_eco` to exist before tick 0.
- **Re-measure r28's shelter routes through `setWorld`** before trusting any biome claim about them.
- The population collapse is still the dominant problem and is now measured properly: 2.6 of 12.

Carried forward: incremental floorplan (scoped in r28); relDecay 0.01 erasing relationship memory;
decideEvery 6 discarding 69% of contact; 0 kills in 20,000 ticks; the colony never raids; lexicon
needs a second growth path; camp clearing apron; Unity emergent tech, staged building, migration
and ruins; Unity `JobGiver` cooldown; interior walls pushing shadow sprites; colonists born 437
years old; caves one level only.

## Round 30 — three view toggles, and an honest audit of the walls

Verified:
- **Shadows on/off.** One gate at the point every shadow is collected, so it covers scenery,
  colonists, corpses, animals and bushes together. Measured: 1371 shadow elements in the DOM with
  it on, 640 with it off, 1371 again on. (The 640 that remain are wall ink and other dark fills,
  not shadows.)
- **Names instead of numbers.** Colonists already carry `a.name`; the in-world label was hardcoded
  to `{{a.id}}`. It now reads `{{a.nameLabel}}`, which is the name when the toggle is on and the
  id otherwise. Measured: 29 id labels and 55 name strings on screen by default, 0 ids and 84
  names with it on.
- **Action captions.** When a colonist's `act` changes to something worth announcing, the word
  rises over their head and fades over 10 ticks -- `eating`, `gathering`, `taking shelter`,
  `fighting` and so on, from a table of 15. Only on a change, or every pawn would carry a
  permanent caption; `move` and `idle` are deliberately not in the table. Measured: 10 captions
  on screen at once shortly after switching it on.
- All three sit in the Map panel beside Sound and Signs. They render as plain text when off,
  which is the existing `segBtn` inactive style, the same as Sound and Signs.
- `tests/final3.py` across five worlds: 5-13 colonists alive at tick 1500, no page errors.

### The walls: the algorithm was already right, and I should say so

I audited the HTML renderer against `docs/walls-rimworld-linked-atlas.md` rather than assuming
there was something to fix, and most of it already matched:

- The link mask is `Up=1, Right=2, Down=4, Left=8`, which is `Graphic_Linked`'s order exactly.
- All 16 mask variants exist for each of the three materials, in both window and no-window forms,
  plus the corner-filler sprite. The atlas is complete.
- The corner-filler guard is `lk(1,0) && lk(0,1) && lk(1,1)` -- the SE diagonal plus both flanking
  cardinals, which is `Graphic_LinkedCornerFiller`'s rule. Iterating every wall tile and testing
  only its SE corner covers every four-tile meeting exactly once, so it is equivalent to
  RimWorld's four-diagonal version without the duplicate quads.

**The one genuine gap was the link flags.** `ShouldLinkWith` in RimWorld is a `LinkFlags`
intersection, and a wall's flags take in natural rock and the map edge as well as walls and doors
-- which is why a RimWorld wall raised against a mountain joins the rock face instead of showing
an end cap. Agon linked walls and doors only. Added `linksAt`, which also links Mountain (5),
Cliff (12), boulders and out-of-bounds. Hills (3) deliberately does not link: it is walkable
ground here, not a rock face.

**And here is the part worth knowing: it barely matters in practice.** Measured across the five
worlds, 307 camp walls in total:

- rock-adjacent wall sides: **1**
- map-edge wall sides: **0**
- corners meeting the fill rule: **0**, and 0 corner sprites in the DOM

The camp is always sited on cleared flat ground away from rock, and its floorplan is entirely
single-thickness walls, so there is never a 2x2 block to notch. The corner filler ported in r19 is
correct but is dead code for the standard camp; I confirmed the rule still fires by adding a
synthetic 2x2 block and checking it. So the link-flags fix is correct rather than visible, and the
remaining differences from RimWorld are art (grain texture, the lit south strip), not wall logic.

Not done:
- Walls are still SVG sprites rather than a sampled 4x4 texture atlas. That is a rendering
  technique difference, not a behaviour one, and nothing in the audit suggests it would look
  closer for the effort.
- If RimWorld-style thick walls or rock-abutting camps are wanted, the floorplan has to produce
  them -- which is the incremental-floorplan work scoped in r28.

Carried forward: incremental floorplan; the population collapse (mean 2.6 of 12 at tick 6000,
2 of 5 worlds extinct, r29); determinism breaking between tick 2200 and 2500 with the
`stepPlanetEco`/`ecoFor` lazy-creation hypothesis; re-measuring r28's shelter routes through
`setWorld`; relDecay 0.01; decideEvery 6; 0 kills in 20,000 ticks; the colony never raids; lexicon
second growth path; Unity port items; colonists born 437 years old.

## Round 31 — the house is built by colonists, tile by tile

Dyl, mid-round: "rooms should be built like how its done in rimworld by pawns". So the timer goes.

### What changed

Before this, `stage = floor((tick - shelterT) / BUILD_T)` revealed one whole room every 120 ticks,
free, with no labour and no materials. Now:

- **`store.built`** is a set of the camp tiles that have actually been raised (whitelisted in the
  tick's store rebuild at 4635, or it would be dropped -- see r29).
- **`applyCamp`'s `tileOn`** consults it: a house wall or floor exists when somebody built it. The
  room group still decides whether a room is *open* to build; `built` decides whether each tile is
  standing. So you watch a wall go up tile by tile rather than a room appear whole.
- **`campSig` includes `BUILT.size`**, or the cached early-return would freeze the build.
- **`stage` now counts finished rooms, not ticks**: the next room opens when the one before it is
  fully standing, so the house grows at the pace the colony can build.
- **`campTodo(built)`** is the queue, exposed from engine scope (CAMPW0/CAMPF0 live there). Walls
  before floors -- a room with its floor down and no walls keeps nothing out.
- **A `build` work type**, a `build` act that walks to a queued tile, spends one unit of wood or
  stone (by `wallMatFor`), and raises it. One tile per visit.
- **`BUILDKEEP = 10`**: construction never takes the last logs.

### Verified

On one world: shelter discovered at tick 868, 43 tiles standing by 1500 (walls 15 -> 55), queue
empty at 120 tiles by tick 12000, and `store.mats.wood` drawn 46 -> 1 -> 0 as they spend it. The
house is earned.

Two things the measurements taught me, both worth more than the feature:

- **Building used to take the last log.** In the first version wood sat at 0 for thousands of
  ticks while the walls went up, so nobody could craft clothing. The tundra runs died with
  `walls 15, built 0, techs 2` -- they froze before even discovering shelter, against 73/0/13 on
  the old timer. Hence `BUILDKEEP`.
- **Build work had to rank with clothing, not with chores.** Offered only in the candidate list at
  priority 3 it never won, because the food-security rule returns `gather` on almost every tick in
  a colony this hungry: `built` stayed 0 for 12000 ticks. It is now an early return gated on the
  colonist being fed (`sat > 0.45`) and the reserve being intact.

### The measurement problem, which is the real finding

I ran a 5-world A/B and read it as a regression: mean population 3.6 -> 2.6, extinctions 1/5 -> 3/5.
Then a follow-up run of what I believed was a changed build gave 2.0 and 3/5 -- except the edit had
silently failed, so **it was the same code as the run that gave 2.4 and 4/5**. Identical code, one
world set, materially different answers.

So I measured the noise. 15 runs of the unchanged build:

    BEFORE  n=15  pop mean 3.00  sd 2.94  median 2.0  extinct 5/15 (33%)
            pops: 4 4 0 2 0 6 9 0 1 0 6 7 0 5 1

**The standard deviation equals the mean.** Standard error at n=15 is 0.76, so a difference has to
clear about 2.1 to mean anything. Every 5-run comparison in this session -- including r29's deposit
A/B -- is inside the noise and should be treated as unmeasured, not as evidence. The run-to-run
spread comes from the r29 determinism bug (divergence after ~2200 ticks, not `Math.random`, not
`Date.now`), which is now the thing blocking every gameplay decision.

The AFTER arm at the same n is noted in the next entry.

Carried forward, reordered by what blocks what:
1. **The determinism bug** -- until identical runs give identical results, no balance change can be
   evaluated. Hypothesis in r29: `stepPlanetEco` fires on `tick % 100 === 0 && this._eco`, and
   `_eco` is created lazily by `ecoFor`, which the render path also calls.
2. **The population collapse** (mean 3.0 of a starting 12 at tick 6000, a third extinct).
3. Runtime room extents, now much easier with build state per tile.
4. relDecay 0.01; decideEvery 6; 0 kills in 20,000 ticks; the colony never raids; lexicon second
   growth path; re-measure r28's shelter routes through `setWorld`; Unity port; colonists born 437
   years old.

## Round 31b — the build loop lands at no survival cost

The AFTER arm of r31 at n=15, against the n=15 baseline in the previous entry:

                        mean   sd    median  extinct      sat    built
    BEFORE (free timer) 3.00   2.94   2.0     5/15 (33%)  0.171   0.0
    walls + floors      1.07   2.41   0.0    12/15 (80%)  0.039  34.6
    walls only          3.33   3.05   3.0     5/15 (33%)  0.253  16.3

Charging for both walls and floors was lethal: 80% of colonies dead by tick 6000 against 33%,
z = 2.6 on the extinction rate, p < 0.01 -- outside the noise floor, unlike every 5-run comparison
earlier in this session.

The framing that matters: **this did not create a problem, it removed a crutch.** The old timer
handed the colony about 63 walls for free regardless of what it could afford, which was a survival
subsidy masking the collapse measured since r27. Charging for shelter simply exposed that the
colony cannot pay for it.

The fix was not to lower numbers until it passed. Floors are trodden ground, not construction:
queueing them doubled the work (120 tiles against 65 walls) and the material bill for no shelter
benefit, since a room keeps the weather out when its walls close. Only walls are built now; an
opened room's floor is simply there.

Result: identical extinction rate to getting the walls free (5/15 both), satiation better
(0.253 against 0.171), and mean population 3.33 against 3.00 -- which is inside the noise, so the
claim is **no detectable regression**, not an improvement. `tests/final3.py` across five worlds:
4-14 colonists alive at tick 1500, no page errors.

So the house is earned rather than given, and it costs the colony nothing it was not already
paying. 16.3 tiles standing on average at tick 6000, against 65 for a finished house -- most
colonies are still mid-build when they fail, which is the collapse problem, not the build loop.

## r32 — determinism hunt (NOT FIXED; narrowed hard)

Dyl asked to fix determinism before roofs. Determinism is **not fixed**. Roofs not started.
Harness saved in `tests/determinism/` so this resumes cold.

### The bug, measured precisely
Two runs of identical code on the same world diverge. Uninstrumented (`uninstrumented.py`,
no rng wrapper, no instrumentation of any kind): 5 fresh pages at 3000 ticks gave 4 distinct
state hashes, population 11/12/12/12/12.

`first_diverging_tick.py` (6 pages, order-stable per-tick projection) pins it exactly:
- first differing tick is **always 1093**, never earlier, never later
- pages fall into **exactly two outcome clusters**, split ~50/50
So it is one binary branch at one fixed tick, not drift.

### What is ruled out (with the evidence)
- **Environment reads in the sim.** 0 occurrences of Math.random / Date.now / new Date /
  performance.now / requestAnimationFrame / setTimeout / getElementById / querySelector /
  getBoundingClientRect / offsetWidth / innerWidth / devicePixelRatio / navigator / document /
  localStorage / WeakMap / WeakRef across all 1436 lines of `advance` (4643-6078), and across
  ENGINE scope (1-3600). art.js has 2 Math.random but both are inside `mockDecide`, reachable
  only when LLM mode is on (off by default) — still a real determinism bug for LLM mode.
- **Start state.** `exhaust_fields.py`: at tick 1092, of **259** own fields across the component
  and the engine, exactly **2** vary across 6 pages — `__host` (the DOM node) and `_rebakeMs`
  (a `performance.now()` duration that is written at 3989 and never read anywhere). All 257
  sim-relevant fields are identical, as is the whole of `state` (full sorted deep diff: 0 fields).
- **RNG alignment.** 8 pages at waits of 400/700/1500 ms: identical state hash, identical engine
  sizes, identical all-12-cache fingerprint, and identical next 4 rng outputs. Stream is aligned.
- **The out-of-state caches.** `_Q` (per-agent Q-tables, full q-vectors), `_PV`, `_TX`, `_away`,
  `_burnT` hashed per tick for 1100 ticks across 4 pages: zero divergence.
- **Render.** Patching `__agon.render = () => null` for the whole run: still diverges (5 pages,
  3 distinct). Render also never touches `this.rng` (0 occurrences past 6093). `advance` calls
  `setState` exactly once, as its last statement.
- **The satellite painter.** Killing `_satW` + stubbing `_sat.prep`: diverges *more* (3 distinct
  vs 1), so not the cause.
- **Transcendental JIT instability.** `micro_transcendental.py`: sin cos tan exp log pow (both
  forms) ** atan atan2 hypot sqrt cbrt, 400 inputs each, digested cold then after 300k warmup
  iterations — **all stable**, byte-identical. So this is NOT last-bit float drift.

### The one decisive asymmetry
`jit_flags.py`: with `--js-flags=--no-opt`, 4 pages are **byte-identical**. With default JIT,
4 pages give **4 distinct** hashes. Since the transcendentals are provably stable, `--no-opt`
is *masking* something timing-related rather than fixing float math. Instrumenting the run also
pins the outcome to one cluster, which points the same way.

### Where it has to be
Identical `state`, identical all 257 enumerable fields, identical caches, aligned rng — yet the
tick-1093 branch flips. The remaining input is therefore **closure-scope state not reachable by
property enumeration**: a `let`/`const` inside `ENGINE()` (1195) or inside a bundle module, which
`Object.keys` cannot see. Next round: instrument at source level (counter/log inside ENGINE,
not a wrapper) and bisect tick 1093's own execution.

### Fixed this round
- **`setWorld` leaked 8 of 12 per-world caches.** It reset `_Q/_K/_KC/_away` only; `_burnT`,
  `_TX`, `_PV`, `_eco`, `_busy`, `_dec`, `_calls`, `_culture` survived a world change, so a new
  world inherited the old one's learning, toxin rolls, burn clocks and provisioning roster.
  Measured as a tick-1 divergence between two runs of the same world in one page. Now all 12
  are cleared. No behaviour change on a fresh page (they start empty) — verified: 3 pages at
  1000 ticks identical, alive=14 built=8 techs=9 walls=23, no page errors.

### Found, NOT fixed (needs a decision from Dyl)
- **`engineFor` memoizes engines: `ENGINES[id] || (ENGINES[id] = ENGINE(...))` (3709).**
  Re-entering a world returns the *same* engine object with every closure mutation from the
  previous visit intact (campSig, grass spread into TER, CAMPON, scenery). So "new game, same
  seed" resumes a dirty world instead of a fresh one. I did not clear it: the memo is presumably
  what lets you walk back to an already-visited macro cell and find it as you left it, so
  clearing it trades world persistence for determinism. **Which way?**
- **`this._culture` is read at 5224 but written nowhere in the codebase.** The cultural-inheritance
  path for a new colonist's Q-table (inherit the colony's accumulated learning rather than only
  the best living teacher's) is dead code and has never run.
- **`mockDecide` (art.js 1918, 1931) uses `Math.random`** for goal choice and reply delay, so
  LLM-mock mode is nondeterministic by construction. Left alone: it is off by default and the
  fix needs a seeded rng threaded into art.js.

### Not done
- **Roofs.** Deliberately not started: the point of fixing determinism first was to make the roof
  change measurable, and it still isn't. Say the word and I will either keep hunting at source
  level or build roofs accepting that A/B results below ~2.1 population remain inside the noise.

## r33 — determinism FIXED (root cause: random comparator in Array.prototype.sort)

### Root cause
`moveTo`'s sidestep fallback shuffled the 8 neighbour offsets with
`[...8 dirs].sort(() => r() - 0.5)` (old src line 5200). **V8's `Array.prototype.sort` calls the
comparator a different number of times depending on whether the calling frame is optimized.**
Measured directly (`tests/determinism/sortcmp` logic, mulberry32 rng, 8 elements):

- unoptimized (cold): **14** comparator calls
- optimized (hot): **8** comparator calls
- and the resulting permutation differs in **200 of 201** seeds tested

The comparator draws from the colony rng, so the moment TurboFan tiered up the frame containing
that sort, the run consumed a different number of draws, the rng stream desynchronised, and every
later tick diverged. Whether tier-up happened before or after the first time a colonist got boxed
in decided which way a run went — hence a *fixed* first-divergence tick with *two* stable outcomes.

### Why it took so long to see
Every way of observing it moved it, because observation changes tier-up timing:
- `--no-opt` → deterministic (always cold, always 14 draws)
- `--always-turbofan` / `--always-opt` → deterministic (always hot, always 8)
- an `Error().stack` label on each draw → pinned to the cold outcome
- enabling the existing `mvDbg` flag → pinned to the cold outcome
- inserting 13 no-op `ph()` statements into `advance` → pinned to the hot outcome
- heavy per-tick full-state dumps → pinned to one outcome
Only a *counter* on the rng was light enough to leave the bug intact, which is what finally
measured it: at tick 1093 the two clusters took **129 vs 115** draws, a 14-draw gap — one
8-element shuffle's worth.

### How it was localised (in order, all evidence in tests/determinism/)
1. `uninstrumented.py` — real, 5 pages / 3000 ticks gave 4 distinct hashes.
2. `first_diverging_tick.py` — first difference always tick 1093, two stable clusters.
3. `exact2` (full-precision `String(number)`, no rounding) — ticks 1..1092 **bit-identical**, so
   no float drift and nothing to quantize; a non-state input had to be read at 1093.
4. `classify.py` — classified each page, then diffed all 262 component+engine fields between a
   genuine canonical and a genuine deviant page at tick 1092: only `__host` (a DOM node) and
   `_rebakeMs` (a `performance.now()` duration that is written and never read) differed.
5. `draws3` — draw counts 129 vs 115 at tick 1093. A branch, not arithmetic.
6. Symptom check: `hap` differed by exactly 0.003 = the `grief ? 0.15 : 0` term in `hapT` times the
   0.02 EMA rate, i.e. downstream of one colonist stepping to y=11 instead of y=12. A movement flip.
7. 14 draws ≈ one 8-element random-comparator sort → micro-tested the sort → root cause.

Ruled out along the way, each with evidence, not inspection: clock/DOM/`Math.random` reads anywhere
in the tick path (0 occurrences across all 1436 lines of `advance`, all of ENGINE scope, and art.js
outside the LLM mock); render (stubbing it still diverged, and it never touches the rng); the
satellite painter (killing it diverged *more*); all 12 out-of-state caches; transcendental JIT
instability (13 functions stable cold vs hot at magnitudes 1 to 1e15); FMA contraction (10 patterns
stable; x86_64 anyway); every engine rng stream (all fresh-per-call except `rs`, used once at
worldgen); `MARS` (round-trips through state, `marInit()` returns a fresh object); `bfs`'s reusable
stamped buffers (stamps strictly increase, cannot collide).

### The fix
Fisher-Yates in place of the sort: exactly `ds.length - 1` draws, every time, tier-independent,
and unbiased (a random comparator is not a fair shuffle anyway). One site; it was the only
randomised or side-effecting sort comparator in the codebase (checked all 18 `.sort(` call sites
in Main.dc.html and art.js).

### Verified
`tests/determinism/verify_fixed.py` — fresh pages, no instrumentation, exact full-precision hash:
- 6000 ticks, default world: 3/3 identical (alive 6, built 50)
- 9000 ticks, default world: 3/3 identical (alive 6, built 50)
- 4000 ticks, seed 21 temperate: 3/3 identical
- 4000 ticks, seed 7 tundra: 3/3 identical
- no page errors in any run
`jit_flags.py` — `--no-opt` and default now produce the **same** hash (`1shorr9`); before the fix
`--no-opt` gave one value and default gave 4 distinct ones. That is the direct confirmation.

### Consequences to know about
- **Every A/B baseline from r1-r32 is void.** The draw sequence changed, so all previous numbers
  (the n=15 noise floor of mean 3.00 sd 2.94 included) were measured on a sim that silently forked
  mid-run. The noise floor has to be re-measured before any future A/B means anything — and it
  should now be much tighter, since identical inputs finally give identical output.
- A debug hook stayed in `advance`: `window.AGON_TR = <tick>` labels every rng draw taken during
  that one tick with its call site. Off by default (one comparison per tick). Determinism was
  verified with it present.
- Still open from r32, unchanged: `engineFor` memoizes engines so re-entering a world resumes a
  dirty one (needs Dyl's call — world persistence vs determinism); `this._culture` read but never
  written; `mockDecide` uses `Math.random` so LLM-mock mode is still nondeterministic.
- Seeds 21 and 7 finish 4000 ticks with `built=0` — pawn construction never starts there. Separate
  issue (shelter discovery), not new.

### Not done
- **Roofs.** Determinism was the gate and it is now open: a roof change can finally be A/B'd
  against a stable baseline. Next round.

## r34 — noise floor re-measured; roofs designed, NOT implemented

No source changes. Roofs are a proposal awaiting a go, as asked.

### Determinism gate (passed)
tests/determinism/verify_fixed.py, exit 0: 6000 and 9000 ticks on the default world and 4000
ticks on seed 21 temperate and seed 7 tundra, three fresh pages each, exact full-precision
state hash, no page errors. Repeat-run variance is exactly zero.

### The noise floor
Old floor (mean 3.00, sd 2.94, n=15) is void twice: the draw sequence changed in r33, and it
mixed run-to-run nondeterminism with world-to-world variance. Those are different things, and
the first is now zero.

New panel, tests/noise/panel.py: 12 biomes x seeds 3 and 21 = 24 worlds, fresh page each,
24 distinct world hashes. At 6000 ticks: alive mean 2.50 sd 3.44 (min 0, max 13, median 0),
walls 36.25/20.94, built 21.21/19.70, techs 9.38/4.85. Extinct 13/24 = 54%. No page errors.
Raw rows in /tmp/mar/panel6000.json (ephemeral; re-run the panel to regenerate).

Comparison method for every future A/B: same 24 worlds under both arms, compared as PAIRED
per-seed differences, never two independent means.
- Unpaired MDE on this panel: 2.91 colonists at 80% power. Useless against a mean of 2.50.
- Paired MDE = 2.93 * sd_d / sqrt(24): rho 0.9 -> 0.92, 0.7 -> 1.59, 0.5 -> 2.06, 0 -> 2.91.
- rho is NOT estimable without a real A/B, so the first roof A/B must report sd_d. Expect it
  lower than intuition: any change to the draw count makes the arms diverge outright from the
  tick it first fires. Pairing still removes biome and terrain variance, the big component.
- Halving the MDE needs 4x the panel = 96 worlds, about 60 minutes.

Surviving population is a BAD primary endpoint: median 0, 54% on the floor. Panel now also
records `survived` (time to extinction) and `peak`; use time-to-extinction as primary next
round. Its baseline needs one panel re-run (~15 min) as the roof round's first step.

### The finding that reframes roofs
Shelter is one predicate, FLOORS.has(tile), used at 8 sites in the tick (5479, 5495, 5497,
5587, 5663, 5667, 5694, 5915). Floors are NOT gated on walls being built — source comment:
"a floor is there as soon as the room is opened". So full wall-material insulation (wattle 8,
timber 10, stone 12) arrives the instant a room opens, with no wall standing.

**Built walls currently buy nothing thermally. The r31 build loop has no survival payoff.**

Panel agrees: built>0 worlds had alive mean 1.94 and 9/16 extinct; built==0 worlds had 3.62
and 4/8. Small n and confounded by biome, so not proof that building hurts — but no evidence
it helps, and the code says why it wouldn't.

### Roof proposal (full version in claude/research/roofs-design-and-noise-floor.md)
A. Roof as the last course (low risk): ROOF set + CAMPR0 blueprint, campTodo returns a room's
   walls then its roof, shelter moves off FLOORS. **Not as a hard swap** — only 5/24 worlds
   finish their walls by 6000 ticks (8 never start, 11 partial), so an all-or-nothing gate
   would strand 19/24. Grade insulation by roof coverage instead; safer AND more realistic
   than RimWorld's 75% cliff.
B. Spans, supports, collapse (medium): roof buildable only within span(material) of a support,
   BFS from supports like CDEPTH; losing the last support collapses it, reusing the existing
   cave roof-fall (rubble + harm blunt/blast).
C. Enclosed-room thermal envelope (high): flood-fill the room, relax toward ambient at a rate
   set by wall ins x perimeter + roof ins x area + door leakage, hearth as interior source.
   Replaces the flat additive warmth, so every downstream balance number moves.

Recommendation: A with graded coverage, paired against the panel; then B; C only if B holds.

RimWorld reference (from the wiki, never decompiled source): 6-tile support chaining through
roof, thin-roof collapse 15-30 crush + rubble, constructed roofs cost NO materials and take 65
ticks, room needs >=75% coverage to decouple from outdoor temperature. The three places to be
more honest: charge materials, span by material, insulation by coverage.

### Decision needed
engineFor memoizes engines (ENGINES[id] || (ENGINES[id] = ENGINE(...))), so re-entering a world
resumes a mutated one — "new game, same seed" is not a fresh world. Clearing it trades world
persistence (walking back to a visited macro cell) for determinism across re-entry. Which way?

### Still open, unchanged
this._culture read but never written (cultural inheritance of learning is dead code);
mockDecide uses Math.random so LLM-mock mode is nondeterministic; seeds 21 and 7 reach 4000
ticks with built=0 because pawn construction never starts there.

## r35 — roofs implemented (model A, graded) and measured: NULL, and the experiment was inconclusive

### Shipped
Roof model A behind `AGON_P.roof`, off by default. A room's interior floor tiles get a roof
blueprint (CAMPR0); campTodo hands pawns a room's walls first and its roof only once those walls
stand; roof tiles are raised one at a time from the same material store. Roof keys are floor
keys and CAMPW0/CAMPF0 are disjoint, so wall and roof keys share one BUILT set without colliding.
The eight sites that treated "on a floor" as "under a roof" now call shelt(). Insulation scales
with how much of the room is roofed (floored at 25% once covered). Walls alone cut wind chill in
proportion to wall coverage, so building pays off before the roof goes on. Shelter-seeking aims
at a roof once any exists, else at a floor — without that the seek test and its target disagree
and a cold colonist loops.

### Gates (both passed)
- Determinism: verify_fixed.py all four cases byte-identical over 3 fresh pages, exit 0.
- **Inertness**: with the flag off, every number reproduces r34 exactly — 6/50 at 6000, 6/50 at
  9000, 10/0 on seed 21 temperate, 3/0 on seed 7 tundra. So the A/B below measures the flag, not
  the rewrite that carried it.
- Zero page errors in all 48 A/B runs.

### The A/B (24 worlds, 6000 ticks, paired, tests/noise/ab.py)
| metric | A | B | B-A | sd_d | SE | t | rho | MDE | better/worse/same |
|---|---|---|---|---|---|---|---|---|---|
| survived | 4896.96 | 5051.21 | +154.25 | 1116.39 | 227.88 | 0.68 | 0.61 | 667.69 | 10/8/6 |
| alive | 2.50 | 2.46 | -0.04 | 3.88 | 0.79 | -0.05 | 0.45 | 2.32 | 9/7/8 |
| peak | 13.46 | 13.33 | -0.12 | 0.95 | 0.19 | -0.65 | 0.71 | 0.57 | 6/6/12 |
| built | 21.21 | 27.92 | +6.71 | 29.77 | 6.08 | 1.10 | 0.46 | 17.80 | 10/7/7 |
| techs | 9.38 | 9.04 | -0.33 | 3.96 | 0.81 | -0.41 | 0.65 | 2.37 | 7/10/7 |

Extinct 13/24 in both arms. McNemar discordants: B saved 5, B killed 5 — a perfect null.
**Nothing is significant; every |t| is far below 2.07.** `peak` is the one well-measured metric
(sd_d 0.95, rho 0.71, MDE 0.57) and it is flat, so that is a real null rather than a wide error bar.

Pairing worked better than I predicted: rho 0.45-0.71, not ~0. Record this — it is the first real
estimate and it means future A/Bs on this panel can be powered honestly. sd_d for `survived` is
1116 ticks, so this panel resolves about 670 ticks; for `alive`, 2.32 colonists.

### Why the result does not mean "roofs do not matter"
**Only 1 of 24 worlds ever completed a roof.** 9 built more than A but never finished, 14 built no
more at all. The feature essentially never fired, so this A/B did not test roofs — it tested a
build queue colonists do not finish. The one world that did complete a roof went alive 4 -> 0,
which at n=1 is not evidence of anything.

The upstream blocker predates roofs and was already visible in r34: only 5 of 24 worlds finish
their *walls* by 6000 ticks, so at most 5 could even begin roofing. Roofing roughly doubles the
tile count (todo reaches 61 in some worlds), which makes the ask harder still.

Several worlds show *negative* built diffs (alpine s3 44->0, savanna s3 43->0, jungle s3 38->2).
Checked: those worlds also died much earlier in B (alpine s3 survived 3721 -> 2055), so this looks
like ordinary trajectory divergence after the arms split, not roofs suppressing wall-building.
Not proven though — if the next round wants certainty, instrument BUILDQ occupancy directly.

### Next round should NOT be more roof tuning
The bottleneck is construction throughput, not roof design. Before roofs can be evaluated at all,
colonies have to finish what they start. Candidates, in rough order of cheapness:
- raise the build horizon: re-run at 12000 ticks and see how many worlds finish walls
- cut the roof's material cost (thatch cheaper than wall material, or charge every other tile)
- revisit BUILDKEEP = 10 (the reserve may starve building in material-poor biomes)
- revisit build priority against the food-security early return
Target to measure against: worlds completing their walls by 6000 ticks, currently 5/24.

### Unchanged open items
engineFor memoization decision still owed; this._culture read but never written; mockDecide uses
Math.random so LLM-mock mode is nondeterministic.

## r36 — found the real construction blocker. Two levers measured; neither adopted yet.

Defaults unchanged: both new flags (AGON_P.keep, AGON_P.fibre) are off, and AGON_P.bdbg
instrumentation is off. Nothing shipped as default this round.

### Panel-scale determinism and inertness
The keep A/B's arm A reproduced the r34 panel on **24/24 worlds** (alive mean 2.50, built 21.21,
identical per world on alive+built+techs). That is the strongest determinism/inertness check run
so far — stronger than verify_fixed, which is only 4 cases.

### Answering the r35 candidate list
1. **Longer horizon: closed.** 12000 ticks lifts wall completion only 5/24 -> 8/24. Not the fix.
2. **BUILDKEEP: real but minor.** keep=3 moved completion 5/24 -> 8/24 (5 gained, 2 lost, exact
   p=0.45, unresolved). Survival dead flat: alive diff exactly 0.00, t=0.00, MDE 1.01 (rho 0.89,
   much tighter pairing than the roof A/B's 0.45-0.71). The r31 fear that building takes the last
   log and freezes the colony **does not materialise at keep=3** — useful negative.
3. **Build priority: NOT the blocker**, despite what one world suggested. The single-world probe
   showed 1835 buildable ticks against 237 agent-ticks of building and I nearly acted on it; the
   24-world panel says otherwise. Mean share of ticks: materials at/below reserve **41.4%**,
   nobody fed/watered 20.0%, queue empty 17.2%, buildable 17.9%, no shelter tech 3.6%.
4. Roof cost: not tested; superseded by the finding below.

### The actual blocker (design defect, not tuning)
`wallMatFor` returns **wattle** unless the colony has carpentry (-> timber) or BOTH shaping and
leverage (-> stone). `BUILDMAT` maps **both wattle and timber to wood**. So in a treeless biome a
colony must discover two techs before placing one wall tile, while holding stone and fiber it
cannot spend. Of the nine material-blocked worlds, five average **0.0-0.6 wood**, so BUILDKEEP is
irrelevant there — the resource never arrives.

Evidence: tundra s21, highlands s3, alpine s21 have **no wall material chosen at all** while
holding 12/42/25 stone and 37/49/7 fiber. temperate s21 and badlands s21 chose timber holding
0 and 1 wood. Worlds that build (temperate s3) chose stone and had both.

This also explains r35: roofs looked unevaluable because most colonies cannot build *walls*.

### Fiber-costed wattle (AGON_P.fibre) — works, but taxes technology
Wattle is woven withies, so fiber is the more honest cost. Paired A/B, 24 worlds, 6000 ticks:

| metric | A | B | B-A | t | rho | MDE |
|---|---|---|---|---|---|---|
| survived | 4896.96 | 4774.96 | -122.00 | -0.70 | 0.80 | 511.94 |
| alive | 2.50 | 2.12 | -0.38 | -0.86 | 0.78 | 1.28 |
| peak | 13.46 | 13.46 | 0.00 | 0.00 | 0.98 | 0.18 |
| built | 21.21 | 27.21 | +6.00 | 1.75 | 0.61 | 10.02 |
| techs | 9.38 | 8.54 | **-0.83** | **-1.79** | 0.90 | 1.36 |

**Never placed a tile: 8/24 -> 4/24** — halved, which is the mechanism working. Finished walls
5/24 -> 8/24. Extinct 13/24 both, McNemar 1/1.

But `techs` is the largest |t| in the table and points the wrong way (p ~ 0.09, 2 better / 6
worse). Fiber is contested between walls, clothing and tools, so building now costs technology.
Split by wood availability:

| group | n | techs | built | alive | zero-tile |
|---|---|---|---|---|---|
| wood-poor (avg < 6) | 6 | -1.50 | +15.17 | -0.17 | 5 -> 3 |
| wood-ok (avg >= 6) | 18 | -0.61 | +2.94 | -0.44 | 3 -> 1 |

I expected the tax to fall only on wood-rich worlds (unnecessary diversion) — it does not, it is
worse in the poor ones. So blanket substitution is not the answer.

### Proposal for next round: material fallback, not substitution
Make the wall cost pick what is actually to hand — spend wood when the colony has it, else fiber,
else stone where the techs allow — rather than binding wattle to one resource. That leaves the 18
wood-rich worlds exactly as they are today (no tech tax, no change) and unblocks the 5 dry ones.
People build from what is at hand; this is more realistic than either current behaviour.

Open question for Dyl: in a wood-poor world, fiber-built walls still cost about 1.5 techs. Is
shelter worth that trade, or should wall material be cheaper per tile so it competes less with
tools? That is a design call, not a measurement.

### Also noted
- temperate s3 spends 1737 agent-ticks choosing to build and places 39 tiles (44.5 agent-ticks
  per tile, against 3-6 everywhere else). Some pathological re-targeting. Not chased.
- Five worlds are blocked by food/water, not materials (volcanic s3 unfed 81%, jungle s3 73%,
  highlands s21 72%, alpine s3 72%). No material fix helps them.
- The git remote reports dylandlr/Agon has moved; pushes follow a redirect. Worth updating origin.

### Unchanged open items
engineFor memoization decision still owed; this._culture read but never written; mockDecide uses
Math.random so LLM-mock mode is nondeterministic.

## r37 — vernacular wall material (AGON_P.vern). First significant result, with a real caveat.

Default unchanged (flag off). Not adopted yet — see the open question.

### What the probe found
Of the worlds blocked on materials, five have `shaping` and **none has `leverage`**, while holding
42-215 stone and 0-1 wood. Three had also chosen **timber while holding zero wood**: wallMatFor
asked only what the colony knows, never what it has. That is a defect, not a balance problem.

### The change (behind AGON_P.vern)
- Undressed stone asks for `shaping` alone. Levering big footings is dressed masonry; stacking
  undressed stone is among the oldest techniques there is, so gating all stone behind both techs
  was the anachronism. The WALLMATS note ("courses of shaped stone... big footings levered into
  place") describes the dressed version, which is a different thing.
- Material chosen by **abundance**, not rank, so forested colonies stay in wood and rocky ones go
  to stone. A colony may switch DOWN when its material runs dry — a wall it cannot supply is no
  wall at all. Hysteresis: switch only when the current material is below the reserve or the
  candidate is twice as plentiful, so the choice does not thrash.
- No new material key, deliberately: render draws walls from wallMatNow and filters scenery by
  material, so a fourth key risked unsprited walls for a cosmetic gain.

### Paired A/B, 24 worlds, 6000 ticks
| metric | A | B | B-A | t | rho | MDE |
|---|---|---|---|---|---|---|
| survived | 4896.96 | 5064.08 | +167.12 | 1.09 | 0.83 | 451.17 |
| alive | 2.50 | 2.17 | -0.33 | -0.61 | 0.63 | 1.61 |
| peak | 13.46 | 13.29 | -0.17 | -0.94 | 0.72 | 0.52 |
| built | 21.21 | 29.08 | **+7.88** | **2.09** | 0.52 | 11.04 |
| techs | 9.38 | 9.88 | +0.50 | 0.77 | 0.80 | 1.89 |

- **built t=2.09 against a 2.069 critical value at 23 df, nominal p~0.048** — the first result all
  session to clear significance. But five metrics were tested and Bonferroni would want p<0.01
  (|t|>2.81), so treat it as suggestive, not established.
- **Never placed a tile 8/24 -> 3/24, gained 5 / lost 0, exact p=0.0625.** One-directional and
  clean; the best evidence here, better than the t-test.
- Finished walls 5/24 -> 8/24 (gained 6, lost 3, p=0.51 — unresolved).
- Extinct 13/24 -> 12/24, McNemar 3 saved / 2 killed. Zero page errors.
- **techs +0.50, where fiber-wattle was -0.83.** This confirms the r36 prediction: stone is an idle
  resource and competes with nothing, while fiber competes with clothing, which solves the same
  problem shelter does.
- No trivialisation: peak is flat (-0.17), so reachable stone did not make winter free. That was
  the main risk and it did not appear.

### The caveat, and it matters
The flat aggregate hides a split. Grouping by whether a world newly starts building:

| group | n | alive | techs | survived |
|---|---|---|---|---|
| newly building | 5 | 5.80 -> 3.20 | 10.00 -> 8.60 | 5781 -> 5552 |
| all others | 19 | 1.63 -> 1.89 | 9.21 -> 10.21 | 4664 -> 4936 |

Colonies that newly take up building lose population and techs; everyone else improves slightly.
Building costs labour and material, and at 6000 ticks the colonies paying that cost have not yet
collected the return. Note grassland s21 goes 13 -> 5 alive while still surviving to 6000, and
temperate s3 goes 8 -> 4 with built unchanged at 39, which is ordinary trajectory divergence
rather than a cost of building.

### Open question before adopting as default
Does shelter pay for itself over a longer horizon? Testable: run the same vern A/B at 12000 ticks
and see whether the newly-building group catches up or overtakes. If it does, vern should become
the default on all four of Dyl's axes at once (realism, functionality, experiment value, risk).
If it does not, building is simply a net loss as currently priced, and the next lever is cost per
tile or the insulation ordering — stone ins 12 over wattle 8 is thermally backwards anyway, since
stone has high thermal mass and poor insulation.

### Unchanged open items
engineFor memoization decision still owed; this._culture read but never written; mockDecide uses
Math.random; keep=3 measured free but unresolved (5/24 -> 8/24, p=0.45).

## r38 — vern at 12000 ticks: the tech cost reverses, the population gap does not. Verdict below.

### Paired A/B, 24 worlds, 12000 ticks (same panel, same build, flag off vs vern:1)
| metric | A | B | B-A | t | rho | MDE |
|---|---|---|---|---|---|---|
| survived | 7519.12 | 8064.08 | +544.96 | 0.82 | 0.68 | 1951.91 |
| alive | 3.17 | 3.25 | **+0.08** | 0.12 | 0.70 | 2.03 |
| peak | 13.46 | 13.29 | -0.17 | -0.94 | 0.72 | 0.52 |
| built | 26.67 | 31.46 | +4.79 | 1.39 | 0.58 | 10.09 |
| techs | 10.17 | 10.46 | +0.29 | 0.34 | 0.79 | 2.50 |

Finished walls A 8/24 -> B 10/24. Never placed a tile A 6/24 -> B 3/24 (gained 3, lost 0,
p=0.25). Extinct A 14/24 -> B 12/24 (McNemar saved 3, killed 1, p=0.625). Zero page errors.

### Correction to r37
**The r37 "first significant result" does not survive the longer horizon.** built falls from
+7.88 (t=2.09) to +4.79 (t=1.39) because the BASELINE catches up with time: finished walls
5/24 -> 8/24 and never-placed 8/24 -> 6/24 between 6000 and 12000 ticks with the flag off. So a
good part of r37's apparent effect was the measurement window, not the change. I flagged this
confound before seeing the numbers and it was real. Nothing here is significant.

### Does shelter pay for itself? Partly.
Same split as r37, newly-building worlds vs the rest:

| horizon | group | n | alive | techs | survived |
|---|---|---|---|---|---|
| 6000 | newly building | 5 | 5.80 -> 3.20 | 10.00 -> 8.60 | 5781 -> 5552 |
| 6000 | others | 19 | 1.63 -> 1.89 | 9.21 -> 10.21 | 4664 -> 4936 |
| 12000 | newly building | 3 | 8.33 -> 4.67 | **9.33 -> 11.67** | 9636 -> 9640 |
| 12000 | others | 21 | 2.43 -> 3.05 | 10.29 -> 10.29 | 7217 -> 7839 |

- **The technology cost reverses**: the newly-building group goes from -1.40 techs at 6000 to
  **+2.33 at 12000**. That is the investment story holding for technology — the colony pays up
  front and is ahead later.
- **The population gap does not close**: -2.60 at 6000, -3.67 at 12000. But n=3, it is the same
  handful of worlds (grassland s21 13 -> 5 is most of it), and the group shrank from 5 to 3
  because the baseline caught up on two. Unresolvable at this sample size; do not read it as
  established either way.
- Conditioning on surviving past 6000 (n=14, since a dead colony cannot collect a return):
  alive 5.43 -> 5.57, techs 13.07 -> 13.36. Neutral to slightly positive.

### Verdict and recommendation: adopt vern as the default
Not because the measurements are significant — they are not, and after two rounds of looking,
the effect on survival is best described as **absent**. The case rests on the other three axes:

- **Correctness.** It fixes two genuine defects. Colonies chose timber while holding zero wood,
  because wallMatFor asked only what they knew and never what they had. And all stone was gated
  behind shaping AND leverage, which conflates stacked fieldstone with dressed masonry.
- **Functionality.** Worlds that never place a tile fall 8/24 -> 3/24 at 6000 and 6/24 -> 3/24 at
  12000, gained 3 lost 0 both times — one-directional at both horizons. The build loop stops
  being dead content, which is also the precondition for roofs being evaluable at all.
- **Experiment value.** Material now tracks biome, so rocky worlds build in stone and forested
  ones in wood: different architecture per playthrough, which is the stated goal.
- **Risk: measured and absent.** alive +0.08, extinct 14 -> 12, peak flat, so reachable stone did
  not trivialise winter. The only live worry is the n=3 population gap above.

If adopted, `keep` stays at 10 — keep=3 measured free but unresolved, and changing two things at
once would make the next A/B unreadable.

### Next, once vern is default
Re-run the roof A/B. r35 could not evaluate roofs because only 1 of 24 worlds ever completed one;
with walls reaching 10/24 finished and only 3/24 never starting, roofs finally have a population
of worlds to be measured on. That was the original goal two rounds back.

### Unchanged open items
engineFor memoization decision still owed; this._culture read but never written; mockDecide uses
Math.random; stone ins 12 over wattle 8 is thermally backwards and worth revisiting.

## r39 — decisions taken: vern is the default; engineFor stays as it is

### 1. Vernacular wall material is now the default
`AGON_P.novern` restores the old rule for A/Bs. Verified both directions exactly at 6000 ticks:
with no flags, highlands s3 / grassland s21 / temperate s3 reproduce r37's vern arm on built,
alive and techs (46/45/39 tiles, stone in all three); with novern they reproduce the old baseline
(0 built, alive 7 and 13).

Adopted on correctness, functionality and experiment value, NOT on survival — two rounds measured
survival as unaffected (alive +0.08 at 12000, extinct 14/24 -> 12/24, peak flat). The defects it
fixes are real regardless of any A/B: colonies chose timber while holding zero wood because
wallMatFor asked only what they knew and never what they had, and all stone was gated behind
shaping AND leverage, which describes dressed masonry rather than stacked fieldstone.
BUILDKEEP stays at 10 so the next A/B stays readable.

### 2. engineFor memoization: no change, and the r34 note was wrong
I flagged this as a decision Dyl owed. It is not one. `reloadWorld()` (line 4446) already drops
PLANETS, MACROS and ENGINES and takes a fresh seed, so a genuine restart is covered. The memo's
behaviour on `setWorld` to an already-visited world is *correct*: travelling back to a macro cell
should find it as you left it, trees cleared and all. What I actually hit in r32 was my own test
harness calling setWorld twice in one page and expecting independence, which the panel already
avoids by using a fresh page per world. Closing this; no code change.

### 3. Next: the roof A/B, finally evaluable
r35 could not measure roofs because only 1 of 24 worlds ever completed one. With vern default,
walls reach 10/24 finished and only 3/24 never start, so roofs now have a population of worlds to
be measured on. Arm A is the new default (vern, no roof); arm B adds roof:1. Arm A doubles as a
24-world check that the default flip equals r37's vern arm.

## r40 — roofs measured against the vern default: net HARMFUL, and the cause is a design error of mine

Roofs stay off by default. Do not ship model A as written.

### Paired A/B, 24 worlds, 6000 ticks. Arm A = new default (vern, no roof). Arm B = roof:1.
| metric | A | B | B-A | t | rho |
|---|---|---|---|---|---|
| survived | 5064.08 | 5016.75 | -47.33 | -0.22 | 0.61 |
| alive | 2.17 | 1.83 | -0.33 | -0.47 | 0.27 |
| peak | 13.29 | 13.33 | +0.04 | 0.18 | 0.49 |
| built | 29.08 | 40.21 | +11.12 | 1.88 | 0.44 |
| techs | 9.88 | 9.00 | -0.88 | -1.00 | 0.63 |

**Extinct 12/24 -> 16/24** (McNemar saved 3, killed 7, exact p=0.344). Zero page errors.
Nothing significant, but every survival metric points the same way and extinction is the worst of
them. rho fell to 0.27-0.63 from vern's 0.52-0.83: roofs perturb trajectories far more.

**Metric warning:** the harness's "finished walls" line is NOT comparable across these arms. With
roofs on, campTodo's queue includes roof tiles, so arm B's 1/24 means walls AND roof complete,
against arm A's 8/24 meaning walls alone. Fix the harness before quoting that line again.

### Roofs do now fire, but barely finish
Of the 8 worlds that completed walls in arm A: only **1** also completed its roof in B. Mean roof
tiles raised 8.0, mean still owed 17.6 — roofs get about a third built. So the cost is paid in
full and the benefit, which scales with coverage, is collected at about a third.

### The cause, and it is my error from r35
With roofs on, `rcov` is 0 on an unroofed tile, so insulation is **zero until a roof exists**.
Turning roofs on therefore REMOVES the floor insulation a colony already had, at exactly the
moment it is trying to afford a roof. Cold biomes die in that gap: highlands s3 went 46 tiles
built and 6 alive -> 0 built and 0 alive; alpine s3 45 -> 7 tiles, 5 -> 0 alive; forest s3 and
jungle s21 also went to 0 alive. The 25% floor and the wall wind-shield I added in r35 as
mitigation do not help, because both only apply once there is a roof or standing walls.

I predicted this failure mode in r35 ("if the offset is too small the honest outcome is that
model A makes colonies worse off") and the offset was too small.

### The fix to try next: shelter must never go backwards
Insulation should be additive, not a replacement:
  warmth = wallTerm(wall coverage) + roofTerm(roof coverage)
with the floor/wall term keeping roughly what a floor gives today, and the roof adding weather
protection and heat retention on top. A walled but roofless enclosure genuinely does retain some
heat and block wind, so this is also more realistic than the current all-or-nothing switch.
Under that scheme a roof can only ever improve a colony, so the measurement asks "how much does
it help", not "does it kill them before they finish".

Only after that is the graded-coverage question worth revisiting.

### Where the sequence stands
- r33 determinism fixed; r34 noise floor rebuilt (paired, 24 worlds); r36 found construction
  blocked on materials; r37-r39 vernacular materials fixed it and became the default.
- Walls now reach 8/24 finished and only 3/24 never start, against 5/24 and 8/24 before.
- Roofs remain unshipped: evaluable at last, and measured as harmful as designed.

## r41 — additive roofs: the r40 harm is gone, roofs get built, survival unmoved, and a new bug

Roofs still off by default. One more fix identified before they are worth shipping.

### The r40 harm is fixed
Shelter is the floor again in both arms; a roof adds up to half the floor's insulation again, in
proportion to coverage, so it can only ever improve a colony. Verified inert with roofs off —
highlands s3, alpine s3 and temperate s21 reproduce r40's arm A exactly on built, alive and techs.
The worlds r40 killed now live: highlands s3 alive 0 -> 4, alpine s3 0 -> 8 against a baseline of 5.

### Paired A/B, 24 worlds, 6000 ticks. A = vern default, B = +roof.
| metric | A | B | B-A | t | rho |
|---|---|---|---|---|---|
| survived | 5064.08 | 4914.29 | -149.79 | -1.05 | 0.85 |
| alive | 2.17 | 2.25 | +0.08 | 0.22 | 0.76 |
| peak | 13.29 | 13.33 | +0.04 | 0.57 | 0.95 |
| built | 29.08 | 43.71 | **+14.62** | **3.12** | 0.81 |
| techs | 9.88 | 9.79 | -0.08 | -0.27 | 0.96 |

- **built t=3.12 clears even Bonferroni for five metrics** (needs |t|>2.81). Roofs genuinely get
  built now — this is the strongest result in the whole sequence.
- **Survival is unmoved**: alive +0.08, extinct 12/24 -> 13/24, McNemar 2 saved / 3 killed,
  survived -150 (ns). Roofs neither help nor hurt. rho is high (0.76-0.96), so the pairing is
  tight and these nulls are real nulls, not wide error bars.

### New bug: roof work cannibalises wall completion
With the wall-only metric (now comparable across arms), **finished walls fall 8/24 -> 4/24**,
gained 1 and lost 5, exact p=0.22. Nine of 24 worlds raised roof tiles while wall tiles were still
owed: temperate s3/s21, forest s3, grassland s3, desert s3, alpine s3, savanna s3/s21, jungle s3.

Cause: campTodo queues a room's roof once THAT room's walls stand, and the build act takes the
nearest tile in the queue, so a pawn standing in a finished room keeps roofing it rather than
walking to the next room's walls. Per-room gating was my choice in r35 and it is wrong.

### Next: gate roofs globally, then re-measure
Queue roof tiles only when NO wall tiles remain anywhere, not per room. One condition in campTodo.
Colonies then enclose the whole camp before roofing any of it, which is also the sensible order
for a group that has to survive the next storm. After that, re-run this A/B: if wall completion
returns to 8/24 and built stays up, roofs are shippable as a neutral-but-real feature, and the
graded-coverage and roof-bonus numbers become worth tuning.

The honest position on roofs as they stand: they are a visible, working construction behaviour
that costs labour and returns no measurable survival. That may be acceptable for an observation
game about emergent technology, but it should be a deliberate choice rather than an accident.

## r42 — roof benefits + global build order (measured)
Code shipped in 0831985 (eff damping toward 22, dry-storage spoilage cut, global wall-first
gate in campTodo, campCov coverage cache). Paired A/B over the fixed 24-world panel, 6000
ticks, arm B = `roof:1` (/tmp/mar/ab_roof4.json).

### Headline: the global gate fixed the r41 cannibalisation
| metric | A | B | B-A | t | rho |
|---|---|---|---|---|---|
| survived | 5064 | 5016 | -48 | -0.36 | 0.88 |
| alive | 2.17 | 3.00 | +0.83 | 2.03 | 0.75 |
| peak | 13.29 | 13.33 | +0.04 | 0.44 | 0.92 |
| built | 29.08 | 42.12 | **+13.04** | **2.75** | 0.79 |
| techs | 9.88 | 9.62 | -0.25 | -0.65 | 0.93 |

- **Finished walls: A 8/24, B 7/24** — discordants 1 gained / 2 lost, exact p=1.0. r41's
  regression (8->4, 0 gained / 5 lost) is gone. Wall completion is statistically at baseline.
- **built +13.0, t=2.75, significant**: roofs still get built. The 7 wall-complete worlds in B
  placed up to 57 roof tiles each (jungle s21 built 97 vs 40 in A).
- **alive +0.83 at t=2.03** — just under the 2.069 bar (MDE 1.20). Directionally positive,
  not resolvable by this panel.
- **Extinctions 12/24 -> 10/24**; discordants 3 saved / 1 killed, exact binomial p=0.625. ns.

### What the per-world probe showed (honesty notes)
- **9/24 worlds are byte-identical across arms.** The flag provably changes nothing until a
  colony first clears every currently-enabled wall — no accidental RNG divergence from the new
  code paths (the r33 lesson held).
- **Room unlocking opens windows in the global gate.** Rooms enable over time with techs, so
  "no wall remains anywhere" is true between unlocks, and a few roof tiles trickle in before the
  camp is fully enclosed (probe: savanna s3 placed exactly 1 roof tile at ~t=4750 in such a
  window, then the next room opened and walls resumed). Roofing what already stands before
  expanding is arguably the right behaviour; noted as a deliberate acceptance, not an oversight.
- **The savanna extinction saves (s3, s21: 0 -> 4 alive) are NOT roof thermals.** Both placed <=1
  roof tile; the saves are trajectory divergence seeded at the gate window. Same class as desert
  s3 getting WORSE (survived 4838 -> 2973) and jungle s21 dying after roofing heavily (built 97,
  died t=4002 — labour diverted to 57 roof tiles is a real opportunity cost). Divergence cuts
  both ways; the paired panel is what nets it out.
- **Among the 7 wall-complete (roof-heavy) worlds: 6 improved or held alive, 1 died**
  (temperate s21 5->9, highlands s21 2->6, wetland s21 0->4, highlands s3 6->8, grassland s21
  5->7, forest s3 2->2, jungle s21 4->0). Suggestive that roofs help where they actually exist;
  n=7 proves nothing.

### Not measured
- Dry storage was not measured directly (panel doesn't record spoilage); its effect is folded
  into the survival metrics above.
- The damping coefficient (0.3) and spoilage cut (0.4) are untuned first guesses.

### Shippability
The r41 criterion was "wall completion returns to ~8/24 with built still up". Met: 7/24 at
p=1.0 vs baseline, built significantly up, no metric significantly worse, alive positive at
t=2.03. Recommendation: ship roofs on by default as a real, non-harmful construction behaviour
with plausible benefits; revisit the coefficients once there's a cheaper way to measure the
dry-storage channel. Decision is Dyl's.

## r43 — roofs shipped on by default (verified)
The flag flipped from opt-in (`AGON_P.roof`) to opt-out (`AGON_P.noroof`) in 3100f44: four read
sites in Main.dc.html, plus panel.py's wall-only probe (now forces noroof) and ab.py's default
arm B (now `noroof:1`). Note this flag carries the whole r42 package, including the r35 wall
wind-shield — arm A never had it; what shipped is exactly what arm B measured.

### Verified
- **Inertness, both directions, byte-exact (12/12)**: the new default reproduces r42 arm B's
  hashes and `noroof:1` reproduces arm A's, on a 6-world spot panel spanning both divergence
  classes (tundra s3, volcanic s21 identical-class; temperate s21, highlands s3, jungle s21,
  desert s3 diverged-class). /tmp/mar/r43_inert.txt.
- **Determinism acceptance 3 pages x 4 configs: all exact**. Default world with roofs now ends
  built=113, alive 5 at 6000 / 7 at 9000 (pre-roof: built=50, alive 6/6).

### Tooling note
The first inertness run crashed on import: old r33 hunt scripts in /tmp/mar (bisect.py)
shadow stdlib modules for any script placed there. One-off scripts now go in the session
scratchpad, not /tmp/mar.

### Open (carried)
Food/water-blocked worlds (5); temperate s3 build inefficiency; _culture dead code; mockDecide
Math.random; stone>wattle insulation ordering backwards; damping 0.3 / spoilage 0.4 untuned;
dry-storage channel unmeasured directly; origin URL still points at the old repo name.

## r44 — realins experiment: NOT shipped; spoilage channel measured; r43 reconfirmed 24/24
Code in 40e6bf7: AGON_P.realins (wattle 9 / timber 10 / stone 7) and `spoiled` (cumulative
store.spoiled) recorded by panel.py and paired by ab.py. Two panel A/Bs, 6000 ticks
(/tmp/mar/ab_realins.json, /tmp/mar/ab_noroof.json).

### realins: kill. Extinctions 10 -> 15 (2 saved / 7 killed, p=0.18)
survived -298 (t=-0.92), alive -0.83 (t=-1.14) — ns by t, but every discordant points the
same way and the mechanisms are legible:
- **Heat worlds died of the wattle +1**: volcanic s21 went from 5 alive at 6000 to extinct at
  t=898; savanna s3 and s21 both 4 -> 0. `warmth` is ADDITIVE heat (eff = amb + warmth - chill,
  heatGap = max(0, eff-28) drains hydration), so floor shelter already adds +8 eff in a desert
  and "better insulation" cooks the colony. 0/24 worlds byte-identical because insulation does
  not require walls (rcov is floor-based, the r35 wart) — the +1 touched every world.
- **Cold stone worlds died of the stone -5**: tundra s3 7 -> 0 (died 3782), alpine s3 4 -> 0,
  badlands s21 died ~2000 ticks earlier. (Both smoke worlds and most of the panel pick stone
  under vern — stone-rich maps dominate.)
- Finished walls ROSE 7 -> 10; the failure is purely thermal, not construction.

### The real finding: the insulation model is backwards, like pre-r42 roofs were
The wall-ins term is an unconditional heater. The roof damping (eff -> eff + (22-eff)*0.3*cov)
is the physically right shape: insulation should pull eff TOWARD comfort from both sides,
scaled by actual wall coverage (covAt().wall, cached since r42), not add heat on a floor with
zero walls standing. Until that restructure, any ins-value reordering just redistributes
deaths between hot and cold biomes. realins stays in the code as the experiment record, OFF.
-> r45 candidate: insulation-as-damping, one structural change behind a flag, panel A/B.

### noroof A/B: r43 reconfirmed and the dry-storage channel read
- **Reproduction 24/24 both ways, byte-exact**: default == r42 arm B, noroof:1 == r42 arm A,
  over the whole panel. The r43 flip is fully confirmed.
- **spoiled: noroof +2.42 over roofs (right sign), t=0.84, MDE 8.45** — the dry-storage cut
  exists but is under this panel's resolution, and per-world diffs are divergence-dominated
  (wetland s21 -56 for roofs, badlands s3 +22 against). Not worth tuning the 0.4 coefficient
  until something needs it; the metric is now standing panel equipment.

## r45 — insulation-as-damping: NOT shipped (both variants); the additive heater is load-bearing
Code in 6a9382c (v1) and 994756e (v2), behind AGON_P.insdamp. Flag-off verified byte-exact vs
r42 arm B (the flag-off eff expression is kept verbatim because float multiplication is not
associative). Dead-code finding en route: the r35 wallShield has been identically zero since
r41 (it requires outd && FLOORS, but outd = !FLOORS) — the r43 note crediting the shipped build
with a wind shield was wrong; wind protection on floors comes from outd=false zeroing chill.

### v1 (pure model: no floor warmth, material ins as damping by wall coverage)
- **Significant harm: extinctions 10 -> 16, discordants 0 saved / 6 killed, exact p=0.031** —
  the first significant extinction result of the arc. spoiled +5.9 (t=2.21; fewer roofs ->
  less dry storage). All kills in the cold bootstrap gap: with no floor warmth until walls
  stand, cold colonists freeze-loop instead of building (temperate s21: built 79 -> 0, techs
  10 -> 3, probe confirmed the chain).
- The upside was real: wetland s21 4 -> 16 alive (panel record), temperate s3 6 -> 12 — walls
  damping heat works where the bootstrap isn't lethal. v2's run showed the wetland 16 was
  divergence luck (it evaporated under a +3 perturbation).

### v2 (+3 flat floor warmth kept additive; material term still damping)
- Harm softened, not fixed: extinctions 10 -> 14, 0 saved / 4 killed (p=0.125), built -8.8,
  spoiled +4.0 (t=1.74), never-placed 3 -> 5. The kills moved (highlands s3 8 -> 0, badlands
  s3, volcanic s21, savanna s21); cold worlds that v1 killed partly recovered (alpine s3
  4 -> 8, highlands s21 6 -> 9, tundra s3 survives at 4). Low pairing rho (0.5-0.8): the
  restructure injects large variance either way, and the net is negative in both variants.

### Verdict and what it teaches
The additive rcov*ins heater is physically wrong (r44) AND load-bearing (r45): colonies live
off its full payout from the moment floors exist, and the behavior layer has no compensating
drive — a cold colonist seeks warmth, it does not work to create warmth. Honest insulation
physics is blocked on behavior, not on thermals: the prerequisite is a "cold motivates
building" drive (build act outranking shelter-seeking when walls are queued and materials are
in store), measured on its own first. Until then the shipped additive model stays; realins
(r44) and insdamp (r45) remain in the code, off, as the experiment record.

### Candidates for next round
1. "Cold motivates building" behavior drive (prerequisite for any honest insulation model;
   plausibly helps the shipped model too — build completion is the panel's known bottleneck).
2. Leave thermals; attack the 5 food/water-blocked worlds (no construction change reaches them).

## r46 — workwarm (cold colonists build instead of hearth-idling): measured, recommend shipping
Code in db8ba09, behind AGON_P.workwarm. A merely-cold colonist (temp > -0.75) with a wall
queued, mats above BUILDKEEP and food/water skips the warm-seek/warm-idle pair (dropping the
wrmM hearth lock) and falls through to pickWork, whose first work pick is already 'build';
building itself adds +4 warmth (hard labour keeps the builder warm). Freezing colonists
(temp <= -0.75) still go to the hearth. Flag-off byte-exact vs r42 arm B (3-world spot check
post-rebuild; conditions verbatim when off).

### Panel A/B (6000 ticks, /tmp/mar/ab_workwarm.json)
- **Finished walls A 7/24 -> B 11/24** — discordants 5 gained / 1 lost (p=0.219), the biggest
  move in the arc's bottleneck metric since it stalled at 7-8 in r36. built +5.3 (t=1.04),
  survived +127 (t=0.85), alive -0.17 (t=-0.33), techs +0.1 — nothing significant either way.
- **Extinctions dead even 10 <-> 10** (saved forest s21 and wetland s3 — both finished walls
  and revived; killed badlands s3 and savanna s21; exact p=1.0).
- Mechanistically clean per-world wins: alpine s3 4 -> 10 alive with walls completed (44 -> 82
  built), tundra s3 builds 17 -> 38, forest s21 extinct -> alive at 6000 with 65 built.
  Adverse swings exist (temperate s3 6 -> 2, temperate s21 9 -> 4) but net alive is noise.
- Honest statement: the completion gain is directionally consistent with a legible mechanism
  but NOT statistically resolved (6 discordants); the shipping case is "no significant harm +
  best-ever bottleneck movement + ecological plausibility", the same standard roofs met in r42.

### Recommendation
Ship workwarm on by default (flip to AGON_P.noworkwarm opt-out, r43 procedure: flip, byte-exact
inertness both ways on a spot panel, determinism acceptance). It is also the prerequisite that
makes honest insulation physics (r45's parked insdamp) worth retesting later: with a workforce
that builds when cold, the bootstrap gap that killed insdamp v1/v2 should narrow — a joint
workwarm+insdamp A/B is the natural follow-up experiment after shipping.

## r47 — workwarm shipped on by default (verified)
Flag flipped to opt-out (AGON_P.noworkwarm) in dfe1358. Verified: inertness both ways byte-exact
12/12 on a 6-world spot panel (default == r46 arm B, noworkwarm == r46 arm A; tundra s21,
temperate s21, alpine s3, forest s21, badlands s3, jungle s3); determinism acceptance 4/4 exact
(default world now built=78 at 6000 / 120 at 9000 under roofs+workwarm). The shipped baseline is
now: vern walls + roofs + global build order + workwarm.

## M1 (migration) — scoping note
Full camp re-anchoring touches ~15 interlocked module-level structures (ck-baked OX/OY in
campGrp/ANXK/ROOMX, CAMPDIST cache, TABLE/CRATES/HEARTH/STOOLS/SHELVES/BENCH/BARRELS/RUG/
WINDOWS/DOORS/BLOCK, RAMPS cut at doors, LAKES placed relative to camp, worldgen tree clearing)
— the riskiest change since the determinism hunt if done head-on. Before designing it, M1a
answers the question the design hinges on: in the worlds that die unfed, does food exist BEYOND
reach (migration rescues them) or are the maps barren (migration is a depletion-dynamics
mechanic and the blocked worlds need a different fix)? Probe: forage by distance ring from camp
(<=10 / 11-22 / >22), water distance, death causes, 6 starving worlds.

## M1a probe results — the "food/water-blocked" worlds are mostly HEAT-blocked
Probe of 6 extinct worlds (/tmp/mar/m1a_probe.json): forage by distance ring from camp, water
distance, death causes.
- **Heat-blocked (4/6)**: desert s3 (16 heat deaths), desert s21 (18), volcanic s3 (17) — food
  abundant in the near ring throughout, water 0-7 tiles. jungle s21 also mostly heat (12).
  Migration cannot rescue these; the kill mechanism is thermal.
- **Cold-blocked (1/6)**: alpine s21 (13 cold deaths by t=3000) with 62-119 food at 11-22 tiles.
- **Reach/depletion-blocked (2/6, overlapping)**: jungles. jungle s3: near-ring forage stripped
  to 0.0 by t=3000 while the far ring held 48-75 — 6 starvation deaths beside a full map. The
  one clean case where migration/satellite camps rescue.
- **New systematic finding**: shelter terms are additive warmth, so floors and caves (+6) make
  hot-biome colonists HOTTER — the r44/r45 backwards-model family on the hot side. A cave in a
  desert should cool; shade is neutral.

### Revised next-round order (pending go)
1. **Shelter-never-overheats**: cap shelter warmth (floor ins, cave, tent, lee — not the hearth)
   so it cannot push eff past comfort; optionally caves damp toward 22 like roofs. One flag,
   targets 51 heat deaths across deserts/volcanic/jungle s21, leaves the cold bootstrap intact.
2. **M1 scoped as satellite forage camps** (tents + a forage range extension) targeting the
   jungle depletion pattern — far lighter than full camp re-anchoring (see scoping note above).
   Full re-anchoring stays on the roadmap for nomadism proper, justified by depletion dynamics
   rather than rescue.

## r48 — shade shipped on by default (verified)
AGON_P.shade measured (70d314e), flipped to noshade opt-out (e08a551). Panel A/B: **alive +1.83,
t=3.48 — the first statistically significant survival improvement of the arc**; techs +2.0
(t=2.41); extinctions 10 -> 7 (3 saved / 0 killed: desert s3 first-ever survival, tundra s21
back via cave warmth-holding, badlands s3 revived with 100 built); survived +259, built +7.8;
nothing significantly worse (worst swings: alpine s3 10 -> 7, tundra s3 8 -> 7). Verified:
inertness both ways byte-exact 12/12 (default == r48 arm B, noshade == arm A), determinism 4/4.
Shipped baseline is now: vern + roofs + global build order + workwarm + shade.
Remaining extinct in arm B (7): desert s21, volcanic s3, alpine s21, badlands s21, savanna s21,
jungle s3, jungle s21 — the jungles are the proven depletion-and-reach class (M1's target).

## r49/M1 — scout: NEGATIVE result, parked; the mechanic's true home is the reflex layer
AGON_P.scout went through 8 variants (4fdfb57 + this commit). The honest findings:
- **v1's panel effect was divergence luck, not mechanism.** 19/24 worlds byte-identical (the
  narrowest footprint of the session) and jungle s3's rescue (0 -> 2) looked like the M1a story
  confirmed — but instrumentation showed the trigger's eligible moments number ELEVEN in 6000
  jungle-s3 ticks. The v1 harms (forest s21 built 120 -> 5, wetland s3 alive 4 -> 1) and the
  rescue were both butterfly amplification through those rare calls. r42's savanna lesson,
  re-learned: a save with no mechanism behind it is divergence until instrumented.
- **Why the trigger starves, layer by layer** (each v-iteration eliminated one):
  (1) fog memory returns remembered bushes with food:1 forced, so a stripped world still "knows
  of food" and kbW-empty ~never holds; (2) the agent never stands on a bare remembered bush —
  the knowledge pass busts ghosts at range 7 and the agent retargets mid-walk, so arrival-based
  strikes never land; (3) pickWork's tail is structurally starved: hungry agents are captured by
  the needs reflex (pickWork not called) and fed agents return 'build' earlier, so ANY signal
  computed at the end of the food-security block is evaluated ~11 times per run.
- **Design directive for the next attempt**: the starvation response belongs in the needD
  reflex path, where failed foraging actually happens — "hungry + no reachable known food ->
  directed outward walk instead of idle ghost-chasing". That is a reflex-layer round of its own.
- One discipline catch en route: a v2 `else a.scoutT = 0` wrote a key onto every agent with the
  flag OFF — behavior identical, hash changed; the byte-exact check caught exactly what it
  exists to catch. The whole block is now unreachable when off (verified MATCH post-strip).
- The v8 pop-counting trigger stays in the code behind the flag as the experiment record;
  it is inert off and nearly inert on (11 evaluations), shipped nowhere.

## r50/M1 second attempt — reflex placement also starved; M1 is blocked on the KNOWLEDGE layer
v9 put the outward walk in the needE reflex's stuck-wander (per r49's directive), v10 added a
rolling-window persistence gate after v9 flooded (ungated, transiently hungry agents marched out
and temperate s21's construction collapsed 115 -> 0 in smoke). v10 is clean (flag-off byte-exact
4/4, floods gone) but instrumentation shows the branch can't matter: in 6000 jungle-s3 ticks only
3 of 17 colonists EVER hit the stuck state, max streak 3 against a gate of 20.

**The decisive finding: the terminal state of a starving colony is not "stuck" — it is the ghost
treadmill.** moveTo always has a remembered target because stale shared knowledge never dies:
ghost-busts (bush re-seen bare within 7) are INDIVIDUAL, while hopes are SHARED — tellKnow gossip
and the _K.camp pool recirculate food:true entries for stripped bushes back to agents who had
already busted them. The colony is structurally incapable of collectively concluding "this land
is bare", so no behavioral trigger downstream of knowledge can fire.

**M1's real prerequisite is belief hygiene** (a knowledge round of its own):
- knowledge entries carry a last-seen tick; a fresher sighting (true or false) beats a staler one
  in tellKnow merges and the camp-pool sync, so busts propagate instead of being resurrected;
- optionally, unvisited food:true entries decay after ~a season.
This is also ecologically rich (rumor dynamics, collective memory) and likely matters well
beyond migration. Scout v10 stays in the reflex behind AGON_P.scout as the experiment record —
inert off, nearly unreachable on — shipped nowhere.

## r51 — fresh (belief hygiene): mechanism right, NOT shipped; false hope is load-bearing
AGON_P.fresh (f2ac3bd): timestamped sightings, fresher-beats-staler in tellKnow and the camp-pool
sync, busts set false instead of deleting. Flag-off byte-exact 4/4.

### What it proved (the M1 story is now complete)
- The ghost treadmill dies: jungle s3 starvation 4 -> 1. The r50 diagnosis was right — stale
  shared belief was what kept depletion worlds starving beside full far rings.
- fresh+scout == fresh alone (identical smoke outcomes): honest knowledge makes the r49/r50
  behavioral patch redundant. The right fix at the right layer dissolves the workaround.
- The jungles STILL die, now of heat (s3: 7 -> 16 heat deaths) — M1a's compound diagnosis
  confirmed: with the informational constraint removed, thermal binds.

### Why it is not shipped: panel extinctions 7 -> 10 (1 saved / 4 killed, p=0.375)
alive -0.67 (t=-1.13), built -8.6, techs -1.3 — ns individually, one-directional together. Killed
forest s21, desert s3 (the r48 trophy), tundra s21, volcanic s21; saved badlands s21. Mechanism:
honest far-knowledge re-routes the colony's time budget into long-range foraging; construction
and hearth-tending collapse (tundra s3 built 34 -> 1 while alive ROSE 7 -> 9). **The false
beliefs were load-bearing for sedentism**: the treadmill's short futile trips kept colonists
near camp, where every shipped survival mechanism (walls, roofs, hearth, table, workwarm) lives.
Same family as the additive heater (r44/r45): a wrong model propping up the system that grew
around it. Flag stays as the experiment record.

### What this means for the roadmap
Sedentism in Agon is currently maintained by an epistemic artifact. Honest beliefs naturally
produce ranging/nomadism — which the fixed camp punishes. The real M1 (camp relocation /
satellite camps) is the structure that honest knowledge NEEDS: fix the epistemics and the camp
together or not at all. That pairs fresh with the heavy re-anchoring work scoped under "M1
scoping note" above — a deliberate, larger round, not a quick flag. Heat remains the other open
front (exertion/canopy for jungles; desert s21 + volcanic s3 still die of heat with shade on).

## r52a — live camp anchor (reanchorCamp): the M1 keystone refactor, byte-exact
Commit 6adb106. Founding site OX/OY stays permanent for worldgen (lakes, vegetation, plots,
ramps); a live anchor CAX/CAY now drives everything colonial (inCamp, campDist, blueprints,
doors, rooms, furniture, hearth, beds). reanchorCamp(nx,ny) rebuilds the blueprint sets at the
new site and drops the caches; keys leaving the blueprint stop being managed, so the old camp
is left standing as free permanent ruins. Inertness 3/3 byte-exact (no flag — pure refactor,
must be invisible until something calls it). Direct-call smoke: temperate s21 moved (44,0) ->
(58,6), 52 walls rebuilt in 1500 ticks, 55 old walls as ruins, no errors. Known cosmetic debt:
minimap ox() still reads founding OX, so the viewport rectangle drifts after a relocation.

## r52b — migration (AGON_P.mig): v1 killed by instrumentation, v2 distress-driven
Three bugs on the way in, all mine:
- The first smoke "hang" was diagnosed as unreachable-site pathfinding and "fixed" (067c873,
  BFS reachability gate on candidate sites). Wrong diagnosis — the gate is kept as a guard, but
  the actual cause was:
- a TDZ crash: the trigger read `store.shelterT` ~85 lines before `const store` (8ed6d7a). The
  smoke harness advances inside a setTimeout callback, where a throw rejects nothing — the
  promise just never resolves. Both "hangs" were this one ReferenceError at tick 500.
- The gate probe's first run set biome/seed via AGON_P, which the app ignores — four identical
  "worlds". setWorld() is the only way; worth remembering before trusting any probe output.

### v1 (gather-distance trigger) — 0 fires in 48 probed windows, killed
Trigger was "successful gathers average >14 cheb from camp, n>=10 per 500-tick window". Both
gates are structurally starved: colony-wide gather successes run 0-13 per window, and their
distance samples the survivable radius, not the need (agents who range far mostly fail or die
— survivorship bias). The two gates never passed together in any window of jungle 3/21,
desert 21, temperate 21. Same trigger-starvation family as r49/r50 scout.

### The roadmap's own premise is false
M1 assumed blocked worlds die because "known resources within reach are exhausted". The camp
knowledge pool says otherwise: 13-29 known-true bushes within cheb 12 of camp in every dying
world, the whole time it dies (fresh:1, so busts are recorded). Colonies do not die out of
local depletion in the knowledge map — they die of heat, with thirst/starvation downstream.
Migration-as-food-following has no honest signal to fire on.

### v2 (distress trigger, da0595a) — fires exactly where colonies die
On >=2 deaths to the land (starvation/thirst/heat) per 500-tick window — which the probe shows
happens only in dying worlds (temperate's worst window: 1) — aim migSite at the centroid of
known food beyond cheb 12 (>=2 entries required), take the best water-scored reachable site,
cooldown 2000, shelter established. Deterministic, no RNG. Smoke: inertness MATCH 4/4, moves
fire at t=1000 in jungle s3 + desert s21, quiet in temperate; **desert s21 goes 0 -> 5 alive**
(the colony breaks camp at t=1000 and lives). Jungle s3 moves twice and still dies of heat.

### Panel, arm B = fresh:1,mig:1 — null overall, but the attribution splits cleanly
alive -0.25 (t=-0.40), walls -6.5 (t=-1.48, fresh's construction collapse again), extinctions
7 -> 8, discordants 2 saved / 3 killed (exact p=1.0). The identities tell the real story: all
3 kills (desert s3, tundra s21, volcanic s21) are on r51's fresh kill list; the 2 saves are
badlands s21 (fresh's save in r51) and **desert s21 — mig's save, matching the smoke**; and
forest s21, which fresh alone killed, is no longer killed with mig present. Within the limits
of cross-panel comparison: mig looks mildly protective, fresh remains the liability, and the
r52 pairing hypothesis dissolved when the trigger became distress-driven (v2 needs no belief
hygiene). mig:1-alone panel running — that is the ship/park arm.

### Panel, arm B = mig:1 alone — null, harmless; SHIPPED on product grounds
Fired in 4/24 worlds (hash-identical elsewhere): forest s21 4 -> 12, temperate s21 8 -> 6,
wetland s21 10 -> 8, jungle s3 0 -> 0. Extinctions 7 = 7, zero discordants. Means all ns and
mildly positive (alive +0.17 t=0.46, walls +4.8 t=1.72, built +7.1 t=1.26; alive MDE 1.05).
Without fresh, desert s21 never fires (identical trajectory) — its save needed the combined
arm, so it stays unclaimed. Ship rationale, stated plainly: this is NOT a measured win. The
panel served as the kill gate (r44/r45 precedent) and found no harm; migration is the first
item on Dyl's social wishlist, the keystone M2/M3 (status-led relocation, fission) build on,
and the mechanism is verified end-to-end (distress-only firing, reachable water-scored sites,
ruins persist, cooldown holds). Default-on as of this round; AGON_P.nomig opts out.
Inertness 8/8: nomig == pre-ship baseline hash, new default == ab_mig arm B hash, on
jungle 3 / forest 21 / temperate 21 / desert 21. New reference hashes: ab_mig.json arm B.

### r52 carried items
- fresh stays killed; desert s21's combined-arm save is evidence that belief hygiene becomes
  affordable once the camp can follow honest knowledge — re-test fresh AFTER the heat round.
- Heat is now the confirmed binding constraint in every blocked world (M1a + the r52 probes).
  The next survival round should attack exertion/canopy/night-walking, not knowledge or camps.
- minimap ox() still reads the founding anchor; viewport rectangle drifts after a relocation.
- Trigger edge: a death at exactly dtick = tick-500 leaves the window between probe and fire
  (seen on jungle s21); harmless, documented here so a future probe mismatch isn't chased.

## r52 audit — the measurements grilled; one claim retracted, one strengthened
Adversarial pass over the whole r52 measurement chain (Dyl: "systematically analyze, deep
research and debug the measurements"). Checks and verdicts:

### Retraction: "colonies do not die of local depletion" was belief, not ground truth
The claim rested on the camp knowledge pool (13-29 known-true bushes within 12 of camp in
dying worlds). Ground-truth probe (actual bush food, nomig baseline): in BOTH jungles the real
food within cheb 12 collapses to 1-2 at t~3000 — the moment the death spiral starts — and
stays there. Local depletion is REAL in jungles. What is false is that the colony can know it:
true entries go stale because dying colonies stop revisiting (fresh can't help — busts need a
visit within 2). Corrected claim: the roadmap's exhaustion premise was ecologically right and
epistemically unusable; the distress trigger remains the right available signal, for the right
reason. Desert is the opposite and the pure thermal case: food within 12 GROWS 45 -> 84 while
the colony dies of heat beside it.

### Strengthened: the 6000-tick "mildly negative in fired healthy worlds" washes out at 12000
12k-tick two-arm runs on the fired worlds: temperate s21 converges 12 = 12, wetland s21
converges 16 = 16 (the -2s at 6k were transient relocation cost), forest s21's win PERSISTS
(nomig 4 vs mig 11). Jungles/desert extinct in both arms at 12k. No persistent harm observed
in any fired world; the ship stands.

### Corrections to the r52 record
- walls/built are contaminated in fired worlds: ruins stay in WALLS and rebuilds re-count in
  store.built (wetland 111 -> 222 is two camps, not productivity). The "means mildly positive"
  reading partly reflects this. Construction metrics are not comparable across arms wherever a
  move fired; alive/extinctions/survived are unaffected.
- The v2 code comment claimed the distress trigger "fires only in dying worlds" — the panel
  falsified that (temperate/forest/wetland s21 moved and live). Comment fixed (7fbba30).
- Time-to-extinction ('survived', a roadmap M1 endpoint) had never been analyzed: done, null.
  Extinct-both worlds die at the same tick under mig (jungle s3 -1 tick despite two moves).
  Migration neither saves nor delays a dying colony at 6k; it only changes live-world outcomes.

### What held up
- Arm A is byte-identical across ab_fresh / ab_migfresh / ab_mig and equals the shade-era
  baseline — the cross-panel fresh-vs-mig attribution is sound.
- 'alive' counts colony agents only; extinction logic correct; McNemar exact values correct.
- fatalCause is a priority chain where 'thirst' outranks 'heat', so 'heat' counts are
  conservative — some thirst deaths are heat-driven. "Thermal is binding" survives.
- r48 shade (p=0.0020, df=23) survives Bonferroni over the arc's 18 panels on the primary
  endpoint (cutoff 0.0028); under biome-cluster df=11 it is p=0.0051 — fine nominally, short
  of the corrected cutoff. It stays the arc's only measured win, flagged for replication on a
  fresh seed pair if the panel is ever widened.
- Panel power limit, now explicit: a mechanic firing in 4/24 worlds must move ~+6 alive per
  fired world to clear the alive MDE (1.05). The fixed panel cannot certify rare-event
  mechanics; their endpoints need event-level analysis (and ab.py should record move counts).

## r53 — cooling off at the water (AGON_P.nocool opts out): SHIPPED, the largest measured win
Commits 3b52aa4 (mechanic) + this one (ship). The heat round the whole r48-r52 evidence chain
pointed at.

### Probe first (the r52 audit's lesson, applied)
Where heat actually is: 76-93% of hot agent-ticks (temp>0.7) are AT CAMP — not on forage walks
(4-18%) — in 2000-tick summer waves, 42% of them at night in desert, many deaths in bed with
water 4-15 tiles away. That killed three candidate designs before a line was written: exertion
heat, canopy-on-walks, and siesta/night-shift (nights are nearly as hot). The model gap: water
gave zero thermal relief. Dying of heatstroke 5 tiles from a river is absurd, and fixing the
absurdity was the whole mechanic.

### The mechanic (one flag, two halves)
Wading: standing water-adjacent joins the damping family at cave strength (0.5, colonists
only, appended as a conditional IEEE-exact zero in the flag-off arm). Seeking: at temp>0.8 a
colonist makes for the nearest water and stays until temp<0.4 (hysteresis; preempts sleep —
"too hot to sleep"; wading refills the skin and rests like sheltering; the truly starving eat
first; needs waterN>0). Heat's own hydration drain already drove drink trips, so the loop
self-medicates: the mechanism probe shows coolT active 12.4k agent-ticks in desert s21 and the
heat meter never filling — zero deaths of any cause there.

### Panel (arm B = cool:1): alive +4.42, t=3.72 — extinctions 7 -> 1
alive +4.42 (SE 1.19, t=+3.72, p~0.0011 — survives Bonferroni over the arc's 19 panels; the
previous record was shade's t=3.48). survived +588 (t=2.51), techs +1.54 (t=2.11). food -5.96
and spoiled -13.2 are significant but are population artifacts: 4-16 extra mouths eat stores
before they spoil. Discordants: saved desert s21, volcanic s3, alpine s21, badlands s21,
savanna s21, jungle s3, jungle s21 — EVERY food/water/heat-blocked world open since r36 —
killed forest s21 (12 -> 0; starvation/cold/thirst across non-summer seasons, nothing
wading-adjacent; that world's fourth flip in four arms — divergence chaos, priced into the
mean). McNemar 7v1 exact p=0.0703. 0/24 worlds hash-identical: the damping term touches every
drink trip, so this reshuffles all divergence luck; the panel mean is the honest estimate.
New reference hashes: ab_cool.json arm B.

### Carried / notes
- The r48 carried item (desert s21, volcanic s3 die of heat with shade on) is CLOSED.
- s.log is a 5-entry sliding window (setState log.slice(-5)) — never count events from it; the
  smoke's "coolTripLogs=0" was this artifact. Poll state directly (anchor(), coolT, AGON_LOG).
- Re-test fresh (r51, killed) on top of cool+mig someday: its kill list was heat-mediated
  (ranging into heat), and the desert s21 fresh+mig save hints the three interact.
- forest s21 remains the panel's knife-edge bellwether; treat its flips as noise, not signal.

### r53 ship inertness: 8/8
nocool:1 == ab_cool arm A and default == ab_cool arm B, byte-exact, on jungle 3 / forest 21 /
temperate 21 / desert 21 (both directions each). r53 closed.

## r54/M2 — standing status (AGON_P.status): derived leadership WORKS, the drift effect PARKED
Commit 27c2be0; flag stays off. The round's finding is split cleanly in two.

### What emerged (the part that works)
stScore — a weighted sum of productive deed tallies only (hunt x2, build x1.5, fire x2,
gather/craft/fish x1, haul x0.5; endurance counters excluded) — produces real leadership
structure with zero assignment: follow events 1.4k-3.6k per world, concentration topShare
0.48-0.95, leaders are the colony's top providers (gather 51-96, haul 45-90), and succession
emerges free (jungle s3 cycled 8 leaders as they died; desert's stable colony put 95% of
follows on one member). "A leader is a fact in the data" — delivered.

### What the probes killed before any code
The roadmap's effect ("others copy the leader's work pick") is structurally dead: a
rotation-mimicking regretPick monkeypatch (hash-verified inert) counted 0 pickWork tie events
in 18k ticks across 3 worlds. Same starvation family as r49 scout, caught for the cost of one
probe. The act histogram found the real traffic: idle = 8.6% of agent-ticks.

### Why the drift effect is parked: a one-directional negative whisper
Panel (B = status:1): alive -0.04 (t=-0.06, pure null), extinctions 1 -> 3 (saved forest s21,
killed forest s3 / alpine s21 / wetland s3 — knife-edge worlds all; McNemar p=0.625). But every
secondary metric leans negative — survived -244 (t=-1.37), walls -7.6 (t=-1.55), built -7.2,
techs -2.50 (t=-1.92) — the fresh signature: a time-budget diversion. 1.4k-3.6k follow steps
per world displace agents from their next errand, and the clustering buys nothing functional.
mig shipped on null-with-positive-lean; this is null-with-negative-lean theater, and the r44
standard says no. If the visible behavior is wanted for the observation game despite the
whisper, it ships with one flag flip — Dyl's call, stated in the report.

### What M3 inherits
stScore is the status half of fission ("the second-status agent leads their clique out").
Status gets a load-bearing job there — relocation targets, clique leadership — instead of a
cosmetic one. The follow-count instrumentation (this._fol) is the concentration endpoint.

## r55/M2b — friendship (AGON_P.affil): SORTING EMERGES, clustering does not; drift parked
Commits 73b5650 + 8cdf778 + 5a95346; flag stays off. Dyl's criterion: visible clustering only
if emergent. It wasn't — but the round produced the project's first emergent social structure.

### What was built (one flag, local rules only)
Pairwise warmth between colonists: grown by time spent adjacent (awake 1x, asleep 0.25x),
scaled by personality similarity, decaying toward zero (eq ~ rate x co-presence x 3000). An
idle colonist seeks whoever THEY are most bonded to (warmth > 0.6, within 16). No status, no
roles, no structure anywhere in the code.

### What emerged — homophily sorting, the M3 prerequisite
With the v2 kernel (agreement count: dims where |dpers| < 0.2; multiplier 0.3-1.9), bonded
pairs are consistently more similar than the population: simBonded 0.44-0.51 vs simAll
0.30-0.43 in 4/4 worlds. Like gravitates to like through nothing but faster warmth accrual.
This is the relation-graph-with-assortment that M3's fission requires, demonstrated live.

### What did not emerge — and why the drift is parked
No spatial clustering (dispersion unchanged: 6.9->7.0, 7.4->7.8, 8.3->8.0, 8.8->7.6), no
social centers (affection topShare 0.19-0.32), no consistent provider-centering (corr with
stScore: -0.07, 0.17, 0.42, 0.97-on-7-agents). Meanwhile the smoke shows the r54 time-budget
diversion again, worse: alive -0/-4/-5/-1, built desert 103->62, jungle 129->46 — pursuing
distant friends costs real work. Parked on smoke evidence (scout precedent); no panel spent on
a mechanic that fails the ship criterion either way. Two iterations used, as declared.

### Bugs on the way (both mine, both instructive)
- The relc prune floor (0.01) sat above one accrual step (0.0023): decay-then-prune guillotined
  every young bond each tick; warmth was capped at ~0.005 and the first smoke was byte-identical
  to default. Thresholds must be sized against step sizes.
- The v1 similarity kernel (mean |dpers| over 8 dims) compressed every pair to ~0.65 by the law
  of large numbers — homophily had no gradient at all. Averaging kills variance; counting
  agreements keeps it.

### The design insight for M3
In a 10-20 colonist camp where everyone meets everyone daily, affiliation alone cannot break
spatial symmetry — co-presence is too uniform. Clustering plausibly needs a substrate choice
that locks in preference (beds/dwellings chosen by warmth, so friends sleep together and
compound) or faction-scale separation (M3 fission across camps). The warmth graph + assortment
is ready; the expression layer is the open design.

## r56 — personality reaches behavior and language (AGON_P.nopers2 opts out): SHIPPED
Commits 7c11a7f (mechanic) + this one (ship). Dyl's request: "create advanced personality
system using NLP" — scoped by his answers to: staged, deterministic lexical now, LLM dialogue
(TAMU API, plumbing already in state.llm) as its own round; surfaces ranked behavioral depth,
then dialogue/thoughts, then log voice.

### What was there already (audit before building)
pers[8] (bravery, sociability, curiosity, patience, aggression, diligence, empathy, greed),
~22 named TRAITS with fx and pers shifts, archetypes -> defaultWP (work preference was ALREADY
personality-driven), strengths/flaws prose, the emergent glyph lexicon, THOUGHTS categories.
So "advanced" meant consequential and legible, not more dimensions.

### Behavior: four hooks where personality was blind (colonist-only, flag-gated)
- greed p7 -> pack size 1-5 (was flat 3; explicit AGON_P.packN still wins)
- patience p3 -> escalate window 12-36 ticks (was flat 24)
- bravery p0 -> predator fear radius x0.7-1.3 (flag-off arm is x1, IEEE-exact)
- empathy p6 -> tending gate: the kind tend while hungry (sat 0.10), the callous only when
  comfortable (0.45); was flat 0.2

### Language: PLEX, the dim -> adjective lexicon (the LLM round's conditioning table)
timid/brave, solitary/gregarious, incurious/curious, hot-tempered/patient, gentle/fierce,
idle/industrious, callous/kind, generous/greedy. Deterministic epithets on death lines ("A03,
a kind, curious soul, died of heat"); voiced escalate and pack-eat lines keyed off trait
extremes, no r() draws. Smoke: 258-446 voiced lines/world with stable per-agent character
(A06 both "wolfs down" and "calmly weighs": greedy-patient reads as a person).

### Panel (B = pers2:1): clean null — shipped past the kill gate
alive -0.46 (t=-0.55), survived -86 (t=-0.88), built -8.3 (t=-0.83), walls -1.0, techs -0.67,
food +0.04; extinctions 1 = 1; discordants forest s3 killed / forest s21 saved (the knife-edge
pair), McNemar p=1.0. Noted plainly: 5/6 metrics lean weakly negative. No single shipped null
shows anything, but if the next shipped nulls lean the same way, re-audit the baseline for
cumulative drift (a standing watch item). New reference hashes: ab_pers2.json arm B.

### Staged next: the LLM round (llm-roles-later becomes a concrete design)
PLEX + deed tallies (stScore) + bonds (relc, flag-gated) + current need become the prompt
context; TAMU API (state.llm: chat.tamu.ai, Claude-Haiku-4.5) generates dialogue/thought text
only (never decisions, so determinism of outcomes is preserved); tests run mode:'rules'. The
mockDecide Math.random carried item gets fixed in that round.

### r56 ship inertness: 8/8
nopers2:1 == ab_pers2 arm A (the pre-ship baseline) and default == ab_pers2 arm B, byte-exact,
on jungle 3 / forest 21 / temperate 21 / desert 21 (both directions each). r56 closed.

## r57/M3 — fission as defection (AGON_P.nofission opts out): SHIPPED
Commits 4abb9fc, c538685, 00f6ab6, 21e7ea2 + this one. The roadmap's M3 was rewritten twice by
probes before any mechanic code survived contact.

### Probe 1: the roadmap's schism trigger never occurs
With warmth accrual on (fission scaffolding, no drift), the warmth graph is core-periphery in
every world at every threshold: one warm blob + singletons, second components at most bonded
PAIRS (cut temps 0.45-0.62 — warm). "The second-status agent leads their clique out" has no
clique to lead. Root cause: warmth was non-negative — the graph could say "less warm" but
never "divided".

### Probe 2 (after signed warmth): feuds are stress-gated and still don't partition
In-colony violence now turns pairs cold (struck -0.5, striker -0.25, floor -2; prune on |v|;
grudges fade with time, never with forced proximity). Result: desert s21 carries 11 cold edges
(coldest -1.51) at t=3000, healing to 2 by t=6000; every fed world has zero. Real vendettas,
real healing — but feuding individuals stay embedded in the one-camp co-presence blob, so
clique-schism stays blocked architecturally (one camp) and empirically.

### The mechanic the data supports: defection (individual-grain fission)
Every 100 ticks, a colonist (not a child) whose colony ledger is grudge-dominated (summed cold
<= -1, outweighing all warmth) walks out and joins a rival camp — existing faction machinery
carries everything (fac, home, combat sides, rendering). Coded act, emergent occurrence.
Smoke: desert s21 defects in waves (3 at t=1937, 3 at t=3137 — a camp souring in bursts, all
to Redhollow); fed worlds: zero defections, trajectories byte-identical.

### Panel: alive -0.21 (t=-1.23, ns), extinctions 1=1, behavior identical in 22/24 worlds
The whole cost is 5 legible lives in the 2 stressed worlds (desert s21 exodus 9->5, grassland
s3 16->15), and every defector died — which is partly mechanical asymmetry, not ecology: COOL
(r53) is colonist-only, so an exile loses wading the moment they defect. Known, accepted for
now; revisit if rivals ever get the full thermal model. Shipped by the mig/pers2 standard:
wishlist feature (splitting), kill gate passed, and the stress-gating IS the demonstrated
emergence. New reference hashes: ab_fission.json arm B.

### Measurement notes
- First mechanic whose flag-on STATE diverges everywhere (warmth ledgers accrue in all worlds)
  while BEHAVIOR diverges almost nowhere (only where defection fires). Hash mismatch no longer
  implies behavioral divergence on this baseline; per-world alive/built comparisons do.
- The advance-preamble TDZ trap bit a second time (r52b: store; r57: log). Anything above
  'const log'/'const store' must read s.store and defer logging via a pending list (defEv,
  merged where lorePend/soilEv merge).
- DESERT S21 WATCH, escalated: 16 -> 9 (pers2 ship, panel-null overall) -> 5 (fission, ns).
  Two consecutive rounds concentrated their cost in this one world. Next diagnostic candidate:
  does pers2's bravery/fear or pack-size change break the r53 water-cooling equilibrium there?
  Check before the next ship lands on top.

### r57 ship inertness: 8/8 after the flag-fork fix
First pass 7/8: desert s21's new default reverted to 9 alive because the violence->cold gate
read the LITERAL fission key, which the default flip left false (851a20f shipped the fork;
428edf0 fixed it). After the fix: nofission:1 == ab_fission arm A and default == ab_fission
arm B (desert default alive=5, the exodus restored), byte-exact, 8/8 both directions. Ship
checklist addition: a default flip must grep for literal reads of the old opt-in key — the
const rename does not reach them, and only the both-directions inertness check catches it.
r57 closed.

## Desert s21 watch — RESOLVED as a diagnosed emergent chain, not drift
nopers2 on the current baseline: 16 alive, ZERO deaths. pers2 on: 9 alive, causes {violence 3,
starvation 6, heat 1}. The chain: greedy packing (pers2, up to 5/head) drains a marginal
desert larder -> hunger -> impulse attacks (combat's impulse fires at sat<0.3) -> fatal wounds
the callous no longer tend -> grudges -> (fission) defections. pers2 -> scarcity -> violence ->
grudge -> exile, every link independently measured across r56/r57 probes. Ecologically
coherent; cost one world 11 alive across two panel-null ships. Left as-is deliberately — this
is the observation game working — but if Dyl wants desert survivable again, the lever is
greed-hoarding under scarcity (pack size clamped by store-per-head), one line, A/B-able.

## r58/M4 — treaties (AGON_P.notreaty opts out): SHIPPED
Commits fd5c2b5 + this one. The last structural round of the social arc's first pass.

### What already existed (audit before building)
Diplomacy was CONTINUOUS all along: attack bias reads rel.score/100 (-0.35 rs), kills crater
it (killPen), parleys/trades raise it. What was missing: discrete standing (a truce you can
observe, with episodes), and a peace payoff.

### The regime probe set the thresholds
wetland s3 lives in stable peace (rel 87-100, 1759 trades); desert s21 and grassland s3
oscillate -99..+99 (war/peace cycles already, unnamed); savanna/tundra/badlands pin near 0;
temperate drifts to war late. So: truce sworn at rel.score >= 60 (reachable in 5/8 probed
worlds), torn below -20 or by the kill penalty that already exists. While standing: attack
bias -0.5, raid appetite -0.6 (symmetric — rivals damp too), trades carry +0.5 insight.

### Smoke: the mechanic names what the diplomacy was already doing
grassland cycles swear/break/swear/break/swear (3 episodes); wetland swears at t=242 and holds
5759 ticks; desert swears at t=298 and goes 5 -> 16 alive — the truce defuses the
pers2->scarcity->violence spiral before it starts. The desert tragedy and its prevention are
now both emergent outcomes of the same machinery.

### Panel: alive +0.00 exactly; secondaries all positive; SHIPPED
Desert +11 cancels temperate s3 -5, temperate s21 -5, tundra s21 -4 to the decimal. Zero
extinction changes, zero discordants. built +9.7 (t=1.57), walls +2.2, techs +0.5, food +0.7.
Open on record: BOTH temperates lost ~5 (2/2 in one biome — mechanism unknown; the truce damps
both sides, so it is not one-sided pacifism; candidates: trade-time displacement, the hot
insight rate at 0.5/trade with trade counts in the thousands). First levers if a follow-up
round investigates: insight 0.5 -> 0.1, or damping asymmetry. New reference hashes:
ab_treaty.json arm B.

### Social arc, first pass complete (Dyl's wishlist vs shipped reality)
migration SHIPPED (r52) · leaders MEASURED, drift parked (r54) · friendship + homophily
sorting EMERGED, drift parked (r55) · personalities SHIPPED (r56) · splitting-as-defection
SHIPPED (r57) · treaties SHIPPED (r58) · hostility/relations/parley/mating/tech pre-existed.
Remaining from the list: group tactics (M5), pair bonds (M6), full camp-level fission (needs
multi-camp architecture), LLM dialogue (deferred by Dyl).

### r58 ship inertness: 8/8
notreaty:1 == ab_treaty arm A and default == ab_treaty arm B, byte-exact, on wetland 3 /
grassland 3 / temperate 21 / desert 21 (both directions each; desert default alive=16, the
truce-saved world, confirmed in the shipped baseline). r58 closed; social arc first pass done.

## r59/M6 — pair bonds (AGON_P.bonds): built correct, PARKED as dormant — births never run
Commit b524e4c; flag stays off (and does nothing on, outside the sandbox). The smoke found the
real story: s.births is a sandbox toggle, unset in panel/default runs, so the organic birth
block NEVER executes — zero births in all 8 smoke arms, flag-off inertness 4/4 MATCH, flag-on
byte-identical too. The roadmap audit's "Mating EXISTS" row is hereby corrected: the code
exists; the feature is dormant. All population change in real runs is deaths and defections
from a fixed worldgen roster (which varies by world — the "Run started with 12 agents" log
line is the default scenario's text, not a count).

### What r59 adds, for when births exist
Mate choice sorts eligible fathers by mutual warmth (fission ledgers) with distance tiebreak
(the old rule was nearest-wins); a birth adds +0.5 mutual warmth between colonist parents.
Pair stability would then emerge from the choice->bond->choice loop — measured as repeat-pair
births, distinct pairs, partners per mother, infant survival. The mechanic and its metrics are
ready; they await the births round.

### The decision that is Dyl's, not the standing go's
Making births default-on changes the whole sim's character (population growth, every world,
every difficulty balance — the block has a 24-colonist cap and fertility/fed gates, so it was
designed to be on-able). That is a product call. When made, the round is: births default-on
A/B first (its own big panel), THEN bonds A/B on top.

## M5 — group tactics: audit row CORRECTED, no round needed
Probe (fight-intent concurrency, 4 worlds, current baseline): combat is already collective.
grassland s3 spends 92% of its 2,342 fight-ticks at 2-8 concurrent intent-holders; desert
brawls reach 13 simultaneous; defend intents run 25-2,369 ticks/world — the allyR join code
(defend/backup at the combat site) produces group fights routinely. The roadmap's "ABSENT —
raids and defense are individual decisions" was wrong. Genuinely absent: raiding parties
(raid intent fired 7 ticks across 4 worlds — the hunger gate rarely opens), long-range
alarms, shared target selection. No probe shows colonies losing fights for lack of these, so
building them is solution-first; parked until a failure mode demands them.

## Roadmap sweep complete — M1-M6 all dispositioned (one session, r52-r59)
M1 migration SHIPPED · M2 leadership MEASURED/parked · M2b friendship: sorting EMERGED/drift
parked · M3 fission-as-defection SHIPPED (+ signed grudges) · M4 treaties SHIPPED · M5 tactics
ALREADY PRESENT (audit corrected) · M6 pair bonds BUILT/dormant (births off by design).
Four audit-table rows corrected along the way (relations not pairwise -> built; mating
dormant; tactics present; fission precondition absent -> redesigned). Open product calls for
Dyl: births default-on (unlocks M6), LLM dialogue (deferred), temperate treaty question,
multi-camp architecture. Baseline: walls, roofs, order, workwarm, shade, mig, cool, pers2,
fission, treaty. Reference hashes: ab_treaty.json arm B.

## r-ui-chrome-pick — chrome direction decided (A "Field Notes" + ember accent)
- Built both candidates live on the app (docs/chrome-candidates/), published comparison artifact.
- Stress-tested A's bright-biome risk on tundra s3 mid-storm: separation holds (borders/shadows,
  not value contrast). Pick: A, with B's #d8a43b ember-amber as accent. Details in DESIGN-revamp.md.
- Fertile-soil decals lightened 0.78→0.9 (they impersonated shadows; Dyl flagged). Render-only.
- Appearance-genetics audit done: genome rich, gap = style-as-culture (queued round).
- Next: full chrome build round (typography, icons, alerts, chronicle panel, border pass).

## r-anim-legibility — event grammar fixes + terrain decal texture (render-only)
- Dyl's crops decoded: crop 1 = elevation-wall crosshatch + flat dark fertile-soil blob
  (terrain, confirmed again: rich/grav are smoothLoop cluster fills at Main terrInner);
  crop 2 = lion pack attacking an elephant (lions legitimately diet on szc<=5; elephant
  def 0.9, fear 0 — stands its ground) rendered with no attack grammar.
- Fixes shipped (all render-layer, no sim writes, panel hashes untouched):
  1) rich/grav patches get hand-texture (organic flecks + sprout curls / pebbles), clipped
     to their paths — they were the only untextured ground, which is why they read as
     stains/shadows. 2) act 'build' now maps to the existing ag-work hammer stroke (it fell
     through to idle — construction animation was literally unmapped) + chips particles via
     fxOf. 3) predators locked on an adjacent target (p.tg) play ag-clunge toward it;
     the target braces away (ag-cbrace); render-side only, read from p.tg.
- Verified: zero pageerrors over ~15k ticks across probes; lion-on-elephant moment
  captured on savanna s21 t280 (scratchpad frames/lunge_zoom3.png) — reads as a hunt now;
  gravel pebbles + soil flecks visible (soil_zoom3.png).
- Chrome verdict overridden by Dyl: Hearth & Hide direction, but FULL redesign required.
  docs/UI-redesign-spec.md written: IA (ambient/glance/study/workshop), component
  inventory incl. Chronicle + Bonds tab + Knowledge fog-of-tech, UX testing strategy
  (legibility matrix, observer task tests w/ <=3-clicks/<=20s targets), phases 0-4.
- Queued sim round surfaced: build DURATION (walls appear in 1 tick — root cause of
  construction reading broken) -> nobuildt flag + 24-world panel.

## r60 — real construction (BUILDT) + true portraits + tech-emergence audit
- Portraits: the top-bar chips passed only strength+palette to Pawn — mannequins. Now they
  pass the full appearance set (ge genome, sex, body genes, build/grow/old, mood expression,
  worn armor/clothing/weapon via wornKey); scale omitted so big agents don't overflow 34px.
  Verified by screenshot: chips match the in-world pawns.
- BUILDT (flag nobuildt, default ON pending panel): wall segments take work-ticks
  (wattle 4 / timber 6 / stone 9) instead of appearing in one tick. Mats commit at start;
  progress in store.bprog only while underway (absent when flag off -> serialization
  untouched); started segments finish first; several builders can share one. Render:
  construction-site ghost (dashed frame + fill rising in wall-material tone, bsites layer).
  Inertness: nobuildt vs ab_treaty arm B = 3/3 byte-MATCH (temperate s21, savanna s21,
  tundra s3). Behavior smoke: progress ticks 67/128, build acts 67/164, outcomes shifted
  both directions (temperate 9->12 alive, savanna 12->9) -> 24-world panel running
  (ab_buildt.json; arm B also records tech timelines).
- Tech emergence audit: ALREADY REAL, default-on (s.disc='emergent'). tinker() experiments
  from held/nearby materials; odds biased by need (hunger->food, cold->fire), curiosity,
  intel, bench; per-person a.know, colony-first store.know, watch-and-copy (3 tiles),
  teaching, markmaking records, knowledge LOST when carriers die; loreDerive walks the
  TECH DAG on knowledge patterns incl. experience events (hunt/gather/fish/cold/stormed/
  sheltered/sawwall). Measured timelines are pillar-shaped: firecraft->cooking->shelter->
  shaping before tier-2. Gaps found: store.insight accrues (crafts, truce trades) but
  NOTHING consumes it (vestigial - wire or cut); focusOf() personality-driven experiment
  focus exists but gated OFF by default (AGON_P.foc) - candidate measured round; no UI
  (Knowledge panel = redesign Phase 3).
- Construction-site z note: ghost z-index (y+1)*TS-2 sits just under south neighbors.

## r60 verdict — BUILDT SHIPS (default on, nobuildt opt-out)
- Panel note first: my first panel run used a wrong biome list (coast/mediterranean/steppe/
  taiga instead of canonical badlands/forest/highlands/volcanic) — the 8 "mismatches" were
  comparisons against nothing. Re-ran the canonical 8; merged. Canonical extras kept in
  /tmp/mar/ab_buildt_extra4.json. Lesson: the panel's 12 biomes are a FIXED list — read it
  from the previous ab_*.json, never from memory.
- Final canonical 24: arm A (nobuildt) 24/24 byte-MATCH vs ab_treaty B. Zero pageerrors.
- Survival neutral: alive +0.46 (t=+0.62), survived +96 (t=+1.00), peak +0.21 (t=+1.10),
  extinction discordants: 1, B-saves (forest s3), McNemar p=1.0.
- Intended cost model: walls -41.8 (t=-11.4)*, built -72.9 (t=-8.1)* — building now costs
  4-9 work-ticks/segment, so colonies raise fewer, paid-for walls. Side-effect: spoiled
  +5.67 (t=+2.30)* — labor shifted off the wall line leaves more food sitting in store.
  Accepted (small, explained); food +1.96 ns, techs +0.54 ns.
- SHIPPED on design-correctness + survival-neutrality (vern precedent). NEW REFERENCE
  HASHES: /tmp/mar/ab_buildt.json arm B (supersedes ab_treaty B).
- Tech pillar order, measured on all 24 canonical worlds (arm B): firecraft 24/24 and
  cooking 24/24 in the first three earned techs; shelter 22/24 and shaping 21/24 in the
  first six. Survival pillars lead everywhere; tier-2 never precedes them.

## r61 — UI redesign Phase 0 (Hearth & Hide v2 foundation + dev/player split)
- Tokens: :root values -> H&H v2 (ground #2a1d14, hide surface #4a3626, hewn border
  #241709 / leather #7a5c40, bone ink #ece2cf / muted #b5a48c, ember signal #d8a43b,
  blood-leaning danger #d07a5a, moss ok #7fa06a) + --font-display (Georgia serif) applied
  to all [data-pbar] panel titles via one CSS rule.
- Sweeps (chrome contexts only, art untouched): panel glass rgba(48,35,27,0.94/0.92) ->
  deeper hide glass; pbar label literal #a89885 -> var(--ink-muted) (12 occ); 9 template
  accent lines #d4c63c -> var(--signal-yellow). 23 art uses of #d4c63c left alone.
- Dev drawer: Tools panel split. Player side keeps Inspect/Topology/X-ray, zoom, Follow,
  Work priorities, Planet/Area/Region/Cave, quick save/load, Main menu, Neighbours.
  WORKSHOP drawer (collapsed by default, hammer toggle in the Tools pbar, dashed fence +
  label) now holds: world size, biome picker, formation scale, all gen sliders, Reload
  world, Border war, and the Agonist generator link (removed from top-right HUD).
- z-fix: the four pbar panels (Tools/Map/Inspector/Log) had no z-index and rendered UNDER
  the z71 HUD legend -> z 85. Pre-existing collision, exposed by opening Tools over it.
- Verified: drawer absent from layout by default, renders on toggle (geometry probe, not
  textContent — sc-if keeps template text in DOM, lesson noted); zero pageerrors; dark +
  snow chrome shots; hashes vs ab_buildt B: temperate s21 + desert s3 MATCH (render-only).
- Phase 1 next: vitals bar (legend dies), alert stack with jump-to, roster chips, time block.

## r60 CORRECTION — BUILDT was broken as shipped; fixed; verdict void, re-panel running
- Dyl's eyes caught it ("make sure construction animations and sprites are added" ->
  stage screenshots impossible to capture -> churn probe): under BUILDT, ZERO segments ever
  completed (temperate s21: 106 starts/0 completions; savanna s21: 90/0; walls flat at the
  scenario's 15 starting walls). The panel's walls -42* was NOT the intended cost model —
  it was construction entirely broken, and I misread it. Ship verdict retracted.
- Root cause (instrumented, not guessed): advance() rebuilds `store` each tick from an
  EXPLICIT field list (line ~4997); store.bprog wasn't in it, so progress reset every tick
  and the "start" branch re-deducted one material per work-tick. Same failure class as
  r55's agents-map relc drop. LESSON (now twice): grep the per-tick rebuild lists
  (agents map AND store literal) for every new persistent field.
- Fixes: (1) bprog carried through the store rebuild (shallow copy; absent stays absent,
  so nobuildt serialization is untouched); (2) cancel refund: an orphaned site returns its
  committed material; (3) permanent gated instrumentation window.__BD (start/cancel events).
- Post-fix measure (temperate s21, 12k ticks): 110 starts, 108 completions, 1 cancel,
  walls 15->61; staged sprites verified in-world (bs_st1.png: stone courses + progress
  strip + builder adjacent).
- Construction sprites/animations (this round, render-only): staged site art per material
  (wattle stakes/weave, timber frame/planks, stone pile/courses) as SVG data-URI on the
  site tile; chips fly while a builder works the site (agbchip); settle ring on completion
  (agbset); ember progress strip. Builder-side hammer stroke + hand chips from r-anim.
- ab_buildt.json B (and its stats + the "pillar order" tech timelines, which ARE still
  valid as measurements of tech emergence — techs don't depend on walls going up — but
  will be re-recorded anyway) superseded by ab_buildt2.json when the re-panel lands.
  Reference hashes remain ab_treaty B for arm A until then.

## r60 FINAL verdict — BUILDT ships (fixed build, corrected panel ab_buildt2)
- Arm A (nobuildt) 24/24 byte-MATCH vs ab_treaty B; zero pageerrors across 48 runs.
- The fixed cost model: walls -7.25 (t=-2.74)*, built -27.7 (t=-4.93)* — A mean 56.6 walls
  vs B 49.4: colonies raise ~87% as much within 6k ticks, paying 4-9 work-ticks/segment.
  (Broken build had B ~15 = nothing built; its "walls -42*" and "spoiled +5.7*" were
  artifacts and are void.)
- Survival neutral: alive +0.42 (t=+0.81), survived +96 (t=+1.00), peak +0.38 (t=+1.81),
  spoiled/food/techs ns; extinction discordants: 1, B-saves (forest s3), McNemar p=1.0.
- SHIPPED. NEW REFERENCE HASHES: ab_buildt2.json arm B (in /tmp/mar and docs/panels/;
  supersedes ab_treaty B and voids ab_buildt.json).
- Tech pillar order re-confirmed on the fixed build: firecraft 24/24 + cooking 24/24 in
  the first three earned; shelter 22/24, shaping 20/24 in the first six.

## r62 — solo construction claims (BSOLO) + window tech ladder + emergence audit
- BSOLO (nobsolo opt-out, panel running): one wall segment per agent; store.bown claims,
  freed on completion/orphan/owner death (progress preserved, adoptable). Inertness:
  nobsolo vs ab_buildt2 B 3/3 MATCH. Default smoke: maxConcurrent sites 12 (one per
  builder — previously all builders funneled onto one segment), 104 completions, walls 81,
  exclusivity held (1 "violation" = legitimate dead-owner transfer).
- Windows (render-only, reads store.techs): colony window tiles without carpentry render
  as plain wall + crude lashed opening (dark gap, stick bars); carpentry upgrades to the
  framed window. Rival huts exempt. Verified same-tile pair (win_prim/win_carp.png).
  Named 'openings'/'glazing' tech nodes = queued flagged round (new discoverables move runs).
- Emergence audit recorded in DESIGN-revamp EB0: when/what-of/who = emergent (tinker+events,
  vernacular materials, agent labor); floor plan = seed-generated variety, NOT agent-driven
  -> EB1a/b/c program specced (shack-first, plan-from-need, site reasoning).
- Panel ab_bsolo.json pending -> verdict next.

## r62b — tech-system ideation session (docs/DESIGN-tech.md)
- Audit corrected two premises: timber walls ALREADY require carpentry (wallMatFor) and
  shelter IS a discovered tech. Real finding: two half-systems — live lore patterns vs
  dead insight economy (costs declared, nothing consumed).
- Decided with Dyl: discovery = patterns-make-reachable + insight pays the cost (r63
  TECHPAY); hard DAG with gap fixes (shelter req binding, storage req binding, new
  'openings' node: no windows at all -> barred openings -> carpentry framing -> glazing
  later) (r64 DAGFIX); shelter ladder windbreak->shack->house (EB1a); loss/spread = a mix
  pending a measurement round (loss counters in panel, rust-as-economy-drain prototype,
  teaching with the social arc), decision gate after.
- Not doing: per-person-only mastery, soft reqs, research-points UI, unflagged gate edits.

## r62c — glossary tech DAG (shipped) + CREW collaboration design
- Glossary Tech tab now opens with the full DAG drawn as a diagram: 4 tier columns,
  prerequisite curves, per-node reqs + insight cost, ember = known by this colony
  (verified: temperate s21 t2500 shows 12/33 lit). Render-only; detail cards unchanged.
- CREW designed (DESIGN-tech.md): relationship-gated build collaboration — joining is the
  joiner's choice (warmth+, no grudge, build identity/gregariousness), team rate rises
  with warmth/skill complement and falls BELOW SOLO on clash/grudge pairs, bad pairings
  decay warmth and dissolve. Implements as flag nocrew + panel AFTER the BSOLO verdict
  (panel still running).
- PROCESS SLIP, logged: rebuilt /tmp/ab while the BSOLO panel was reading it. No harm
  this time (every post-launch edit was render-only, hashes unaffected) but the rule
  exists for the general case — next time stage rebuilds until panels finish.

## r62 verdict — BSOLO SHIPS (with a named watch item for CREW)
- Arm A (nobsolo) 24/24 byte-MATCH vs ab_buildt2 B; zero errors.
- No significant survival harm: alive -0.08 (t=-0.13), peak +-0.00, McNemar p=0.5.
  Intended cost: walls -6.9 (t=-2.90)*, built -13.4 (t=-3.20)* (no segment-swarming).
- WATCH: both extinction discordants are B-kills (forest21, jungle21) and survived leans
  -213 (ns, MDE 437). Not significant, but the signs lean negative where BUILDT's leaned
  positive. CREW's panel must explicitly test whether warm-pair sharing claws back wall
  throughput and flips this lean. Shipped on explicit design requirement (Dyl: one wall
  per agent) + no significant harm. NEW REFERENCE: ab_bsolo.json arm B (archived in
  docs/panels/).

## r63 — TECHPAY (reachable-then-paid tech economy; flag notechpay; panel running)
- Implemented per DESIGN-tech.md: patterns (lore derive) make a tech REACHABLE; the
  colony insight pool pays its cost (PAYRATE 0.5/derive pass, cheapest reachable first);
  fires when paid; knowledge loss unchanged (lost techs re-pay in full — rust round will
  revisit). store.techProg persists progress (absent when flag off; carried through the
  per-tick store rebuild — the bprog lesson applied at write time, not re-learned).
- Insight engine (gated by flag): +2 colony-first discovery, +0.5 independent rediscovery
  (added after savanna smoke showed pool flatline -> near-stall; post-fix savanna pays at
  subsistence and techs keep landing: 12 by t9000, shelter 2040; temperate 17 with surplus
  pooling once pattern-gating binds -> biome-paced arcs, no deadlock).
- Double-off (nobsolo+notechpay) byte-MATCH vs ab_buildt2 B; single-off chains to ab_bsolo
  B via the panel's arm A. Glossary DAG now draws paid/cost fill bars on reachable nodes.
- Panel ab_techpay.json pending -> verdict next. CREW implements after.

## r63 panel 1 — TECHPAY as first tuned: PARKED, retuned, B re-running
- Arm A (notechpay) 24/24 byte-MATCH vs ab_bsolo B; zero errors across 48 runs.
- Endpoint survival neutral (alive -0.25 t=-0.21; McNemar p=1.0, 2 kills/1 save) and
  pacing landed (techs A 13.4 -> B 8.9, -4.46*), BUT the design doc's own validation bar
  failed: median shelter arrival 302 -> 1216 and 3/24 worlds NEVER built a house in 6000
  ticks; peak -0.75 (t=-2.27)* is the echo of that harsher dawn. Parked as-tuned.
- Retune: tier-0/1 costs halved in the TECH table (17 nodes; small insights are small —
  shelter 20->10, cooking 18->9, firecraft 8->4, ...); tier-2/3 keep full price so real
  pacing survives. Re-smoke: shelter 572/408/864 on savanna/tundra/temperate (visible
  delay, no starvation; tundra's cold-pressure patterns + cheap cost = fastest). B arm
  re-running as ab_techpay_b2 (A rows remain valid: flag-off never reads costs).
- Process note: the /tmp/mar stdlib-shadowing rule bit again (import statistics hangs
  there; exact shadow unidentified, __pycache__ suspected). Analysis one-liners now also
  run from scratchpad with python3 -I, per the standing rule.

## r64 — CREW implemented (relationship-gated build collaboration; flag nocrew)
- Per DESIGN-tech.md CREW section: joining is the joiner's per-tick choice (positive
  warmth, no grudge, build identity or gregariousness; the gregarious sometimes misjudge
  and join a sub-par pair); pair rate = crewQ in [0.7, 1.9] from mutual warmth, shared
  patience, sociality mismatch; q<1 pairs REMOVE progress (in each other's way) with
  mutual warmth decay + friction log beats, so bad crews dissolve themselves; claims
  never transfer; q>1 helpers can push a segment to completion.
- Smoke (temperate s21): nocrew arm byte-MATCH vs the exact in-panel build; default arm
  crewTicks 5->32, walls 35->61 (crews claw back the BSOLO throughput loss — the watch
  item's predicted compensator), zero pageerrors. Savanna smoke running.
- Panel after the TECHPAY B2 verdict lands (chain: arm A nocrew vs ab_techpay_b2 B).
- Savanna smoke: nocrew byte-MATCH vs in-panel build (second world); default crewTicks
  26->61, walls 58->58 (crews form but throughput wasn't binding there), alive 15->15.
  Friction pairs: 0 observed in both smokes — rare by design (needs an overeager
  gregarious + hot-tempered pairing); panel-scale will measure the rate.

## r63 FINAL verdict — TECHPAY SHIPS (retuned tier-0/1 costs)
- B2 re-panel (retry-hardened runner, 24/24 rows, zero crashes/errors): survival fully
  neutral — alive +0.88 (t=+0.78), peak -0.42 ns (the first tuning's -0.75* echo is gone),
  walls/built/food/spoiled ns, McNemar p=1.0 (2 B-saves / 2 B-kills, balanced).
- Validation bar passes: shelter 24/24 worlds, median 302 -> 616 (felt delay, no
  starvation); cooking 24/24, 108 -> 218. Pacing lives where it should: techs 13.4 ->
  10.7 (-2.67*), carpentry median 612 -> 2110, markmaking 592 -> 2342 — tier-2 is now a
  real knowledge climb. The DAG's insight numbers and fill bars are live truth.
- SHIPPED. NEW REFERENCE: ab_techpay2.json arm B (archived in docs/panels/).
- CREW 24-world panel launched (arm A nocrew must match ab_techpay2 B; /tmp/ab rebuilt
  to r64 src AFTER the previous panel finished — rule respected this time).

## r64 verdict — CREW SHIPS; stack watch opened
- Arm A (nocrew) 24/24 byte-MATCH vs ab_techpay2 B; zero crashes/errors.
- The BSOLO watch item's prediction CONFIRMED: walls +4.96 (t=+3.09)*, built +14.1
  (t=+3.34)* — warm-pair crews recover the solo-building throughput loss (BSOLO -6.9 ->
  net ~-1.9 vs pre-BSOLO). Survival ns across the board (alive -0.83 t=-1.81, peak +0.08,
  McNemar p=1.0, one discordant).
- STACK WATCH (new): full default (BSOLO+TECHPAY+CREW) vs pre-stack ab_buildt2 B —
  endpoint alive dead flat (-0.04, t=-0.05) and techs -1.92* intended, BUT extinction
  discordants run 3-0 against (alpine21, forest3, tundra21; McNemar p=0.25 ns) and
  survived leans -248 (t=-1.77 ns). One-directional on marginal/harsh worlds: slower
  tech + solo building bite hardest where the margin was thinnest. EB1a (shack-first:
  cheap early shelter BEFORE the full plan) is the designed fix — its panel must check
  those three worlds specifically.
- CREW's emergence claim (crews form along warmth lines beyond chance) is NOT yet
  measured — panel rows carry no pair data; a dedicated instrumented probe (permutation
  test at join moments) is queued with the emergence dossier. No claim until measured.
- SHIPPED. NEW REFERENCE: ab_crew.json arm B (archived in docs/panels/).

## r65 — EB1a shack-first implemented (flag noeb1; panel running)
- Two mechanisms: (1) until carpentry+markmaking, only room0 ("the shack") is open to
  build — under the all-walls-before-roofs rule its roof lands seasons earlier (temperate:
  roofed t2659, room1 gate held 9000 ticks, zero violations); (2) windbreaks extended:
  a freezing UNSHELTERED agent raises one at camp too, drawing hide/fur from the shared
  store when their own carry is bare.
- Gate lesson (diagnosed, fixed): first version gated camp windbreaks on NOT knowing the
  shelter tech — tundra21's second death wave froze at camp at -1 AFTER learning shelter
  but before any wall rose. Knowing walls in theory warms nobody; gate is now
  freezing+unsheltered, not tech-ignorant.
- Honest finding from the marginal-world diagnosis (tundra21 deep dive): the first death
  wave is STARVATION while freezing (sat 0, far from camp, foraging at -0.95) — famine-led,
  not shelter-led. Windbreaks now rise (3 on tundra21, 13 temperate) but single-seed
  outcomes still swing (forest3: 3 alive one run, 0 the next). Stopped tuning to single
  seeds — that is what the panel is for. If EB1a reads aggregate-neutral+ and the
  marginals stay dead, the stack-watch hypothesis moves to the food economy under
  TECHPAY pacing, not shelter.
- Inertness smokes: noeb1 vs ab_crew B MATCH (temperate21, tundra21+retest, savanna21).

## r65 verdict — EB1a SHIPS; stack watch ESCALATES to a famine investigation
- Arm A (noeb1) 24/24 byte-MATCH vs ab_crew B; zero crashes/errors.
- Best survival lean in the stack: alive +0.75 (t=+1.92, just under threshold), peak ns,
  techs ns; walls -9.5* / built -8.4* are the intended plan-gating shape, not harm.
  One discordant (wetland3, B-kills), McNemar p=1.0. SHIPPED.
  NEW REFERENCE: ab_eb1.json arm B (archived in docs/panels/).
- Named marginals: alpine21 / forest3 / tundra21 all stayed dead in BOTH arms — EB1a
  neither saved nor harmed them. Confirms the deep-dive: their deaths are FAMINE-led
  (sat 0 while foraging in deep cold), not shelter-led.
- STACK WATCH ESCALATED: current default vs pre-stack ab_buildt2 B — alive +0.71 ns
  (aggregate healthy) but extinction discordants now 4-0 AGAINST (alpine21, forest3,
  tundra21, wetland3; McNemar p=0.125). One-directional and strengthening. Next measured
  round is a FAMINE INVESTIGATION on those four worlds: where does the early food economy
  fail under the stack (TECHPAY's later cooking? labor sunk into BUILDT/BSOLO? forage
  radius in cold?) — diagnose with instrumented runs BEFORE any fix is proposed.

## r66 — famine investigation (diagnosis complete; T1FREE panel pending)
- Probe 1 (famine_probe, pre-stack vs default on the four dead worlds): labor histograms
  and store-first-empty ticks IDENTICAL between arms; death waves uniformly 'starved' at
  t1792-1841 entering winter 1 in both; cookT doubled under the stack (64->132/140,
  156/168->288/292). First read blamed TECHPAY's cooking delay. Too narrow — see below.
- FALSIFIED FIX #1 (PRESS): crisis-directed payment (mean sat<0.4 -> food line jumps the
  queue at triple budget). Inert smoke passed, but cookT unmoved on 3 of 4 worlds and all
  four still extinct: colonies aren't hungry at t64-140 when the delay happens; they're
  hungry at t1700 when it's too late. REVERTED, never committed.
- Layer factorial (5 configs x 4 worlds): full 0/0/0/0; -TECHPAY 3/0/2/5; -CREW 0/0/0/7;
  -EB1 0/0/0/3; pre-stack 2/4/5/4 (alpine21/forest3/tundra21/wetland3). TECHPAY is the
  dominant killer (rescues 3/4 alone); wetland3 is a tipping-point world (any layer off
  saves it); forest3 needs TECHPAY plus another layer off (interaction, unattributed).
- The telling detail: every TECHPAY-on arm ends with 2-6 techs, every TECHPAY-off arm
  with 5-10. forest3/tundra21 under the stack end at {firecraft, shelter} — cooking fired
  at t132-140, was LOST in the first death wave, and never re-fired for 4000+ ticks. The
  harm is a RECOVERY asymmetry on top of the delay: a lost tech cost full re-pay from an
  insight pool nobody feeds while starving, and needed its patterns continuously
  reachable for 8*cost ticks, where instant-fire arms catch one pattern flicker.
- FALSIFIED FIX #2 (REPAY): lost techs keep their paid progress (re-fire instantly when
  patterns return). Inert smoke passed, but forest3/tundra21 still ended {firecraft,
  shelter} — the lost patterns were never RE-LIVED in the TECHPAY timeline, so free
  re-fire had nothing to fire. REVERTED, never committed.
- SHIPPED CANDIDATE (T1FREE, flag not1free): tiers 0-1 fire on pattern match; the insight
  economy paces tiers 2-3 only. Rationale: the survival line (cooking, shelter, storage,
  bedding — all tier 0-1) is subsistence practice lived into existence, not cumulative
  research; payment-gating it both delays it past the winter-1 stock-up window and
  deadlocks recovery after a death wave. DESIGN-tech's assumption "payment never
  deadlocks a survival-critical tech" is FALSIFIED; the r63 halving of tier-0/1 costs
  was the design fighting itself. Smoke: not1free vs ab_eb1 B MATCH (temperate21,
  tundra21); default rescues tundra21 (4 alive, 13 techs — recovery works) and wetland3
  (5), forest3 still 0 (equals the -TECHPAY ceiling; its death is the CREW/EB1
  interaction), alpine21 still 0 (-TECHPAY gives 3; gap is tier-2-adjacent, unexplained).
  Not tuning further to single seeds. 24-world panel running (ab_t1free.json).

## r66 verdict — T1FREE SHIPS; stack watch improves to 2-0
- Arm A (not1free) 24/24 byte-MATCH vs ab_eb1 B; zero crashes/errors.
- Panel A vs B: every metric ns (alive -0.83 t=-1.32; techs +1.54 t=+1.66; food +1.04).
  Extinction discordants 2 rescued (tundra21 0->4, wetland3 0->5), 0 killed, McNemar
  p=0.500. Honest note: the ns alive lean comes from three worlds dropping ~7
  (jungle3, savanna3, temperate21) amid tech-count gains elsewhere (tundra3 10->20,
  savanna3 13->21) — chaotic reshuffle from shifted tech timing, no mechanism found,
  not tuned. SHIPPED. NEW REFERENCE: ab_t1free.json arm B (archived in docs/panels/).
- STACK LEDGER vs pre-stack ab_buildt2 B: alive -0.12 ns; walls -9.67* / built -11.29*
  (intended EB1a plan-gating shape); extinction discordants now 2-0 AGAINST (alpine21,
  forest3; were 4-0). Both residual worlds also die under -TECHPAY alone or need a
  second layer off: alpine21 (pre-stack 2 alive; gap is tier-2-adjacent, unexplained)
  and forest3 (needs TECHPAY plus CREW or EB1 off — unattributed two-layer interaction).
  WATCH CONTINUES on those two; next escalation would be a pairwise factorial
  (noT+noC, noT+noE, noC+noE) on forest3 before any fix candidate.

## UI Phase 1 (in progress, render-only, hash-inert MATCH on temperate21)
- Vitals bar ships: colonists/meals/water/cold/mood-median with warn colors + ~12-day
  unicode sparks (render-side buffer, resets on rewind); click opens Colony panel; the
  mats list moves to Stock where it already lived. Reads the famine at a glance.
- Alert jump-to ships: alert click selects the subject AND pans onto them via the
  existing follow plumbing (zoom >= 2.4). Verified under Playwright.
- Roster chips ship: mood ring (danger pops, ok/neutral translucent), status glyph
  (downed/injured/asleep priority), proportional need micro-bars + 4th mood bar,
  hover = name + current act.
- Still open in Phase 1: time-block merge (season dial + clock + weather + speed +
  minimap into one bottom-right block); alert grouping by subject; pulse on jump-to.

## r66b — pairwise probe on the residual worlds (watch escalation, measured)
- forest3 pairwise (T1FREE default stack): noT+noC 0, noT+noE 0, noC+noE **4 alive** —
  the killer pair is CREW x EB1 TOGETHER; TECHPAY is irrelevant on forest3 post-T1FREE.
  Neither layer alone rescues (r66 factorial: noC 0, noE 0). Hypothesized mechanism for
  r67: a joiner in a q<1 crew produces 0.7 worker-equivalents while a free segment sits
  unclaimed (BSOLO opportunity cost), plus mutual warmth decay souring the colony; the
  designed "bad crews dissolve themselves" pressure is too weak. EB1's stage cap +
  windbreak economy amplifies the slow-build cost on thin-margin worlds.
- alpine21: default ends 6 techs / 0 alive; noT ends 10 techs / 3 alive — the gap is the
  delayed tier-2 line (wells, leverage, metalwork never paid under default). Wells
  missing in an alpine winter is a thirst/cold-chain lead. Watch continues; no fix
  candidate yet (single world, mechanism unverified).
- r67 candidate (flag TBD): joiners feel sustained q<1 friction and leave decisively,
  claiming their own segment (emergent-honest: they know their own patience/warmth and
  feel the arguments; no oracle). Warmth decay + friction log stay — the social texture
  is the point. Ships only through inert smoke + 24-world panel vs ab_t1free B.
- Probe hygiene: techLog extraction in probes returned empty (entry shape mismatch) —
  fix the field names before r67 instrumentation.

## UI Phase 1 — time block (render-only)
- The Map panel becomes a pure time block: minimap, day/night dial, clock, calendar +
  temp, weather + wind, season bar, play/speed. The five view toggles (sound, signs,
  quiet, shadows, names) move to the Tools panel under Inspect/Topology/X-ray.
  Verified by screenshot both panels; zero pageerrors.
- Alert grouping by subject ships: one colonist with several conditions gets ONE merged
  line at max severity ("A01: starving · thirsty") instead of a line per condition;
  multi-colonist categories keep their counted lines. Verified by forcing conditions on
  one agent in a probe page.
- Jump-to pulse ships: an alert click draws a brief ember ring (agjpulse, 2 beats) on
  the subject in world coords, alongside the existing select+follow+zoom. Verified by
  screenshot. UI PHASE 1 COMPLETE. Inertness re-verified after each change (MATCH,
  temperate21 vs ab_eb1 B).
- Noticed (queue): weather label said 'clear' while rain rendered on temperate21 t600 —
  pre-existing display lag, investigate with the chronicle/event work.

## r67 — CREWF: clash penalty is a coordination cost (panel pending)
- Root cause found in the r64 CREW physics: the helper's (q-1)/T adjustment applied even
  with the OWNER ABSENT — a keen joiner in the q<0.95 band subtracted progress all night
  while the owner slept, erasing the day's work. Progress clamps at 0, so the wall stalls
  forever with mats committed and two workers pinned to it. That stall, under EB1's
  windbreak/stage economy, is the wetland3/forest3 famine engine from r66b.
- Fix (flag nocrewf): the negative term applies only while the owner is adjacent AND
  building (coordination cost needs two people coordinating); a helper alone on a foreign
  claim lays material at half pace, never negative. Friction lines, warmth decay and
  grudges untouched — bad pairs still sour and dissolve; they just can't reverse-build.
- Smoke: nocrewf vs ab_t1free B MATCH (temperate21, tundra21). Default spots:
  forest3 0 -> 4 ALIVE (the fix beats full CREW removal there — removal killed good crews
  too; the fix only kills the stall), wetland3 0 -> 4, tundra21 holds 4, alpine21 still 0
  (its gap is the unpaid tier-2 line — separate mechanism, still on watch).
- 24-world panel running (ab_crewf.json): arm A nocrewf must hash-match ab_t1free B.

## UI Phase 2 (part) — Chronicle panel (render + one inert state field)
- s.events ring buffer ships: every log entry also lands in a bounded (500) top-level
  history that NOTHING in the sim reads — verified by grep (only the setState write and
  the Chronicle render touch s.events) and by hash (nocrewf vs ab_t1free B MATCH on
  temperate21 + tundra21; the panel hash is agents+store only, s.events sits outside).
- The Log panel becomes the CHRONICLE: full timeline, newest first, timestamped, deduped
  by (t, text) so rewind+replay can't double entries, trimmed to the current tick,
  All/Warnings filter chips, kept-count. 'L' key and the taskbar button unchanged.
- Probe hygiene note corrected: there IS no store.techLog — the panel runner samples
  store.techs inside its tick loop; future probes do the same.
- Era markers + colonist filter ship (render-only): serif ember Year N · Season
  dividers above each era block, and a third filter chip carrying the selected
  colonist's id — their whole life as a biography feed. Verified by screenshots.
- Knowledge panel ships (render-only, default-arm hash MATCH vs ab_crewf B): fog of
  knowledge in the Tech tab — known techs with discovery ticks recovered from the
  chronicle ring (early ones predate the 500-entry window and show tier only),
  reachable frontier with lived-evidence bars plus an ember understanding (paid/cost)
  bar on tier-2+, and NO listing or counting of unreached techs ('Beyond these lies
  fog'). Carved-token art pass deferred to the Phase 3 visual-language round.
- Structures panel v1 ships as the WORKS tab (render-only, default-arm hash MATCH):
  walls standing, building practice (current wall material), live sites with owner and
  progress bars, builder-credits leaderboard. Per-wall material + build ticks are not
  recorded state — the deeper ledger (material breakdown, rooms detected, build
  timeline) needs its own small state round.
- Ecology rows ship in the Wildlife tab (render-only, default-arm hash MATCH vs
  ab_births B): per-kind population sparklines (the spark fn existed since r5x but was
  never rendered — dead code now wired in), a soil nutrients/organics row, and a
  'Dwindling' overhunting warning (deaths > 3x births AND falling count). UI PHASE 2
  COMPLETE. Remaining UI: carved-token Knowledge art + visual-language pass (Phase 3).


## r67 verdict — CREWF SHIPS; NEW REFERENCE ab_crewf.json arm B
- Arm A (nocrewf) 24/24 byte-MATCH vs ab_t1free B; zero errors.
- Panel A vs B: spoiled -1.58* (less food rots under working crews — the only
  significant metric, favorable); alive +0.71 ns; all else ns. Extinction discordants
  1-1 (forest3 RESCUED 0->4 — the traced mechanism, fixed by physics not tuning;
  forest21 flips dead), McNemar p=1.000.
- forest21 attribution (watch data, not tuning): default 0, nocrewf >0, nocrew 13,
  noeb1 5 — forest21 is broadly CREW-sensitive; CREWF neither causes nor cures it.
  It replaces forest3 on the watch.
- STACK LEDGER vs pre-stack ab_buildt2 B: alive +0.58 ns (first positive lean since
  the stack began), techs +-0.00, walls -9.50* / built -10.33* (intended EB1a
  plan-gating shape), spoiled -3.75 ns favorable. Extinction discordants 2-0 against:
  alpine21 (tier-2 line: wells/leverage/metalwork never paid — candidate mechanism for
  a future TECHPAY pacing round) and forest21 (CREW-marginal). WATCH CONTINUES on both.
- Reference archived in docs/panels/ab_crewf.json. Chain: ...ab_eb1 -> ab_t1free -> ab_crewf.

## r68 — alpine21 diagnosis: FROZEN, not thirsty; NO FIX (watch continues)
- Instrumented run: all 12 deaths at t1782-2136 with temp -0.84..-1.0, mal~0, several
  fully hydrated — the band froze entering winter 1. The r66b "wells too late ->
  thirst" lead is DEAD. Tech was fine: 8 known before the wave (shelter + carpentry
  included); metalwork mid-payment (38.5/52) was erased by knowledge loss in the wave.
- Default vs pre-stack arms both collapse through the same winter (12->0 vs 13->2):
  alpine21 was always a near-wipe; the stack's marginal cost is ~2 survivors of tail
  luck with no single lever. Fixing it would mean tuning global warmth physics to one
  seed — declined per the no-seed-tuning rule. alpine21 stays on the watch as a
  legitimately brutal world; revisit only if a warmth-economy round (clothing/bedding/
  hearth) is motivated by MULTIPLE worlds.
- Probe hygiene: my probe's walls counter (s.world.walls) read 0 everywhere — wrong
  field; the panel's walls metric reads the real store. Use the panel JS as the source
  of truth for walls in future probes.


## r68b verdict — crews form along warmth lines (measured, powered)
- 24-world sweep via the dormant __CJ hook: n=280 join moments with a choice pool;
  chosen-owner warmth 0.3405 vs random-colonist null 0.2959; one-sided permutation
  p=0.0001. The six-world pilot (p=0.061) is superseded. Pair quality at join mean
  1.68, 0% under 1.0 — the gate holds; friction arises only via later decay.
  Caveat + remaining open question (dissolution speed) recorded in DESIGN-tech CREW.

## r69 — DAGFIX (panel in flight: ab_dagfix.json)
- Ships behind nodagfix, all three parts of the r62c design: shelter.req=['binding'],
  storage.req=['binding'], and the 'openings' node (tier 1, req shelter, cost 6) —
  window tiles are SOLID WALL for art AND for hearth light (LHT.wall occlusion) until
  openings; the r62 crude barred opening becomes the openings rung; carpentry still
  frames it. The flag gates the TECH table at build time (art.js reads AGON_P once).
- FOUND AND FIXED on the way in: binding had the same thin-lore bug shelter had pre-r6x
  (tinker-combo-only, min 1, no lived evidence) — invisible until DAGFIX made it a
  prerequisite, whereupon shelter waited to t4112/never. A gathering band handles fiber
  daily: ['ev','gather',60] (calibrated ~t310 temperate21, ~t610 tundra21), gated on the
  flag after the ungated version broke arm-A inertness (lore changes move runs — again).
- Smoke: arm A MATCH (temperate21, tundra21). B spots: temperate21 11 alive (bind/shel
  304), wetland21 16 (172), alpine3 10 alive with the full ladder (binding 812 ->
  shelter 812 -> openings 912); tundra21 0 (shelter lands t1328 in this timeline, dies
  in winter 1) — single-seed spot on a known-marginal world, panel adjudicates.
- Visual verified: wetland21 t2600 (openings undiscovered) shows unbroken wall runs —
  no window gaps — exactly the fog the design asked for.

## r69 verdict — DAGFIX SHIPS; NEW REFERENCE ab_dagfix.json arm B
- Arm A (nodagfix) 24/24 byte-MATCH vs ab_crewf B; zero errors. Panel A vs B: ALL
  metrics ns; extinction discordants 1 rescued (forest21) vs 2 killed (forest3,
  tundra21), McNemar p=1.000. 'openings' is alive: 10/24 worlds discover it within
  their first ten techs. Design-ordered round (Dyl: hard DAG, windows as explicit tech).
- THE KNIFE-EDGE CLUB, named: alpine21, forest3, forest21, tundra21, wetland3 rotate
  between 0 and 3-9 alive across the last four references with no monotone trend.
  Per-world rescue/kill attribution at this margin is rotation noise; the ledger now
  tracks the aggregate instead:
    reference   extinct/24   mean alive
    buildt2         0           9.00
    t1free          2           8.88
    crewf           2           9.58
    dagfix          3           9.75
  The stack trades TAIL RISK for MEAN performance: richer dynamics lift average worlds
  and make marginal ones fully lethal. Stack ledger vs pre-stack: alive +0.75 ns,
  peak -0.71* (first significant ledger negative — smaller peak populations), walls
  -6.25 t=-2.06 (hair under threshold, intended plan-gating shape).
- DESIGN QUESTION FOR DYL: is 3/24 extinct the intended brutality (extinction stories
  are stories in an observation game), or should the next measured round be BIRTHS
  default-on (queued since r5x) — the natural anti-extinction mechanism, letting
  near-wiped colonies actually recover instead of bleeding out?

## r70 verdict — BIRTHS SHIP; NEW REFERENCE ab_births.json arm B
- Dyl's call ("birth by default", 2026-11-28). Arm A (nobirths) 24/24 byte-MATCH vs
  ab_dagfix B; zero errors.
- Panel A vs B: alive +4.58* (t=3.53), peak +9.00* (t=19.3, cap 24 holds), techs
  +2.96* (more minds carry more knowledge), spoiled -17.71* (more mouths, less
  waste), food ns, walls/built ns. Extinctions 2 rescued (forest3 0->10, tundra21
  0->6) vs 1 killed (wetland3 9->0), McNemar p=1.000.
- Chain: extinct/24 3 -> 2; mean alive 9.75 -> 14.33 — the largest single-round gain
  in the project. Stack ledger vs pre-stack flips decisively positive: alive +5.33*,
  spoiled -18.12*, peak +8.29*; residual extinctions alpine21 (brutal by nature, r68)
  and wetland3 (new knife-edge casualty, replaces forest3/tundra21/forest21 in the
  club rotation).
- All four pre-registered success criteria met. The dormant systems births activates
  (gene recombination, mutations, mind inheritance, childbirth warmth bonds) are now
  live in every default run — the sim has generations.


## r71a — knowledge-loss census (measurement; decision gate open)
- 16/24 worlds lose tech; 47 losses / 26 re-derivations (55%); losses cluster at death
  waves; recovery splits on the tier line (tier 0-1 returns, tier 2 rarely). tundra3:
  seven techs lost in one wave, one recovered. Full table in loss24.json (scratchpad)
  and DESIGN-tech loss section. Recommendation to Dyl: keep death-loss, skip rust,
  build TEACHING with the social arc. Gate open — his call.

## r71 — TEACH (Dyl's gate call: teaching only, no rust; panel in flight)
- Mechanism (flag noteach): every 5th tick, at most ONE lesson colony-wide — a warm
  (relW >= 0.15), adjacent, awake, un-starving pair; teacher direction r()-flipped; the
  learner gains one lore pattern the teacher carries (the tech still needs lived
  evidence + tier-2 payment), insight +0.25, both warm +0.01, 20% of lessons make a
  log line ("X shows Y the way of ...").
- Smoke: noteach 2/2 byte-MATCH vs ab_births B. Spots vs the r71a census on the same
  worlds: tundra3 7 losses -> 1 (alive 5->11), alpine3 5 -> 1 (15 alive), temperate21
  1 -> 0; tundra21 6 -> 6 but alive 6->10. Carriers-per-pattern 3.6-12.
- Panel runner now counts lost/regained per arm (pre-registered criteria: losses DOWN
  paired A->B; alive/techs not significantly down; extinct/24 not worse).

## r71 verdict — TEACH PARKED (opt-in AGON_P.teach); reference stays ab_births
- Panel: 24/24 inert; every metric ns incl. the pre-registered PRIMARY: losses 47 -> 49
  (d +0.08, t 0.14), regained 26 -> 29. Worlds with any loss 16 -> 13, extinct 2 -> 1,
  mean alive 14.33 -> 13.42 (ns). The census-world spot wins (tundra3 7->1) were
  single-seed rotation. Primary criterion FAILED -> parked, not shipped.
- WHY (structural, verified in code): loreDerive's colony check uses the UNION of live
  heads' patterns (uni) AND the SUM of live colonists' lived-experience counters
  (ev: hunt/gather/craft/fish/cold/sheltered/sawwall from q.work). Death waves remove
  experienced bodies, the summed counters drop under thresholds, and the tech drops.
  Teaching copies patterns, never experience — it cannot touch the loss mechanism.
  My recommendation at the gate rested on the single-carrier hypothesis; the census
  data supported it only superficially. Owned.
- The real lever: experience must become transmissible (stories / oral tradition /
  teaching that carries a share of the teller's counters). Candidate home: the REM
  sleep design (memory consolidation is where lived days become retellable).

## r72 — REM SLEEP (Dyl, 2026-11-30: "a loop for sorting memories, processing emotions,
## and solving problems occurred during the day"; forgetting = real, his call)
- Diary a.dy (all day): hunger, cold, injury, loss of a loved one (death hook, warmth
  > 0.2), child born (birth hook), materials + ground handled; at REM also the day's work
  gains and friendship/grudge deltas.
- REM fires once per night after 6 ticks of real sleep. SORT: salience = weight x
  (1 + stress/2); top 3 -> a.ltm (cap 10, weaken x0.92 nightly, gone under 0.12); the
  rest FADE. FEEL: stress -0.08; kept losses -> a.grief (mood target -0.08 x min(1,grief)
  — mourning lasts weeks while the memory holds); grudges not kept soften x0.85; kept
  bonds +0.02; rest +0.02 mood. SOLVE: a day with hunger/cold/injury -> 35% a dream-
  tinker over the handled materials at half odds -> "wakes with an idea". Two days with
  no REM: sanity -0.001/tick.
- Smoke: norem 2/2 byte-MATCH vs ab_births B. Behavior verified: memories kept (cap
  fills ~9.5/colonist; cold/hunger/loss/bond dominate), grief accumulates in bereaved
  worlds, ideas and dream lines appear. Spot survival mixed (3 down, 1 up) — panel
  adjudicates (bar: design-ordered feature — no significant alive/extinction harm).
- Next lever this enables: ltm 'hunt'/'cold'/'loss' memories are the raw material for
  STORIES — transmissible experience, the actual fix for knowledge loss (r71 finding).

## r72 verdict — REM SHIPS; NEW REFERENCE ab_rem.json arm B
- 24/24 inert (norem byte-MATCH vs ab_births B); zero errors. Every metric ns.
  alive -1.42 (t -1.27, MDE 3.26), extinctions 0 rescued / 1 killed (forest3 10->0),
  McNemar p=1.000; losses 47 -> 39 (ns), regained 26 -> 19. Chain: extinct 2 -> 3/24,
  mean alive 14.33 -> 12.92.
- Pre-registered bar (design-ordered feature: no SIGNIFICANT alive/extinction harm) is
  met, consistent with DAGFIX's ship under the same bar. Honest caveat: the lean is
  negative and matches the spot direction; the panel cannot rule out a true cost up to
  ~3 colonists per world. WATCH: if the stories round (next) or any later panel shows
  the REM lean persisting, run component attribution (sort / feel / solve sub-flags)
  before anything else.
- Stack ledger vs pre-stack: alive +3.92*, techs +2.83* (first significant techs gain
  on the ledger), spoiled -17.08*, peak +8.67*; residual extinctions alpine21, forest3,
  wetland3.

## r73 — STORIES (design via graph-of-thoughts, Dyl's /graph-of-thoughts run)
- What passes: listeners carry experience TAGGED BY WHO LIVED IT (a.heard[evKey][src]
  = 60% of what the teller carried); it joins the colony's lived evidence in loreDerive
  ONLY when the source is dead (max per source across living carriers, never summed) —
  pure preservation, zero inflation while the source lives. Rejected alternatives:
  copying counters (inflates ev for all worlds, confounds the test); a colony 'oral
  tradition' pool (knowledge held by nobody — not emergent).
- When: one story per evening (tick%50===23) to everyone awake within 4 of the hearth
  who bears the teller no grudge. Which: the teller's REM long-term memory of an
  experience (hunt/gather/craft/fish/build/cold) or a dead person's tale (legacy boost).
  Retelling carries 60% again — tales thin over generations.
- Fixed during smoke: the top story won every evening and became a rerun once heard;
  stories now score by NOVELTY (share of the circle who'd learn something). Measurement
  note: Chronicle keeps 500 events, so log-line counts undercount tellings; the
  in-head census (50-72 dead-source tales carried at t6000 on tundra3/volcanic21) is the
  real volume signal. Inert: nostory 2/2 MATCH vs ab_rem B.
- Panel in flight (ab_story.json). Pre-registered: PRIMARY losses down; alive and
  extinctions not significantly worse.

## r73 verdict — STORIES PARKED (opt-in AGON_P.story); reference stays ab_rem
- 24/24 inert. PRIMARY FAILED: losses 39 -> 52 (d +0.54, ns, wrong direction);
  regained 19 -> 20. Harms reached significance: techs -2.00* (t -2.30), peak -0.88*.
  Extinctions 1 rescued (wetland3 0->8) / 0 killed. Mean alive 12.92 -> 12.58.
- SECOND preservation mechanism to fail on the same diagnosis. Owning it: the r71 claim
  "losses key on summed lived experience" verified only that ev is an INPUT to
  loreDerive, never that ev is the line that BREAKS at loss events. Running the missing
  measurement now (lossattr_probe: per loss event, which LORE lines flipped met->unmet,
  experience vs know-how vs a prerequisite cascade). No further preservation mechanism
  until it reports.


## r73b — loss attribution (MEASURED; replaces the unverified r71 diagnosis)
- lossattr_probe on the ab_rem default (reproduces the baseline's 39 losses exactly),
  per loss event, which LORE lines flipped met->unmet:
    experience-only 16 (41%) | know-how-only (last carrier) 10 (26%) |
    unattributed 10 (26%, snapshot timing) | prerequisite cascade 3 (8%)
- NOT collapse symptoms: experience-only losses happen at median 13.5 alive (64% of the
  world's peak); only 2/39 losses with <=3 alive.
- Mechanism: experience-loss techs sit on tiny SPECIALIST thresholds over lifetime KILL
  counts (footwork hunt>=4, tactics hunt>=14, spearfishing fish>=3). Most colonists —
  and all births-era children — never hunt; one specialist's death takes the tech.
  (binding/gather>=60 also appears: same shape for a common counter when the population
  skews young.)
- Why STORIES failed (data from the r72 REM smoke): REM ranks by emotional weight; a kill
  scores 0.15-0.35 vs hunger/cold/loss 0.5-0.9, and colonists kept ZERO hunt memories
  across four worlds. The experience that carries knowledge never becomes a story.
- r71's claim ('losses key on summed experience') was half right (41% + part of the
  unattributed) and its implied mechanism (death waves) was wrong — owned. Decision on
  the next lever is Dyl's.

## r74-r76 — Dyl's call: apprenticeship AND proud memories AND stories (chained, one flag each)
- r74 APPR (noappr): anyone awake within 2 tiles of a kill/catch gains +0.5 of that
  experience (hunt/fish/spearfish). No r() draws. Targets r73b's specialist mechanism.
- r75 PRIDE (nopride): REM weights hunt/fish gains 0.45-0.75, a FIRST kill 0.85 (birth-
  level), so hunters keep those memories (r73b: zero hunt memories kept before).
- r76: re-test the parked STORY (opt-in) on top of both — now hunters have tales to tell.
- Smoke: noappr+nopride 2/2 byte-MATCH vs ab_rem B. Spots: APPR losses highlands21 5->2,
  tundra3 5->2; PRIDE produces hunt/fish long-term memories (0 before; a fishing world
  fills with catch memories).
- Panels: r74 A{noappr,nopride} vs B{nopride} -> ab_appr.json; r75 A{nopride} vs B
  default -> ab_pride.json (A must hash-match r74 B); run in parallel at Semaphore(2)
  each. r76 after. Pre-registered for all three: PRIMARY losses down; alive, techs and
  extinctions not significantly worse.

## r74/r75 verdict — APPRENTICESHIP AND PROUD MEMORIES BOTH PARKED (opt-in); reference stays ab_rem
- Inertness: r74 A 24/24 byte-MATCH vs ab_rem B; r75 A 24/24 vs ab_appr B. No page errors.
- r74 APPR: PRIMARY FAILED. Losses 39 -> 46 (d=+0.29/world, t=+0.59, ns). Techs +0.54 ns,
  alive -0.33 ns, extinctions 3 -> 1 (rescued forest3 + wetland3, McNemar p=0.50).
- r75 PRIDE (on top of APPR): PRIMARY FAILED. Losses 46 -> 50 (d=+0.17, t=+0.70, ns).
  Techs +0.29 ns, alive +0.21 ns, killed forest3 (6 -> 0, p=1.0).
- Smoke spots did not generalize: highlands21 and tundra3 (5 -> 2 each) were single-world
  luck. That is exactly the "don't tune to single seeds" rule.
- Flags flipped to opt-in: AGON_P.appr, AGON_P.pride. Default is byte-identical to ab_rem B
  (verified on temperate21, tundra21, forest3); opt-in still diverges.
- r76 (STORY re-test on top of APPR+PRIDE) is CANCELLED: its premise was both shipping.
- PATTERN (honest, not significant): four experience-spreading levers in a row moved
  losses UP: TEACH 47->49, STORY 39->52, APPR 39->46, PRIDE 46->50 (4/4, sign test
  one-sided p=0.06). Two readings, untested: (a) spreading knowledge raises techs held
  (APPR +0.54, PRIDE +0.29, STORY was the exception) and every held tech is exposure, so
  a raw loss COUNT punishes success; (b) the lost metric is too noisy to judge a lever:
  MDE 1.45/world against a mean of ~1.9/world, and the same-code arm-to-arm swing is +-8.
- NEXT (needs Dyl): fix the yardstick before another lever. Candidate primary: tech-ticks
  held divided by tech-ticks reached (share of time a reached tech is actually held), or
  losses per held tech. Pre-register it, re-score ab_rem/ab_appr/ab_pride from techLog-
  style in-loop samples (needs the panel to record held-set over time), then decide.

## r76b — why spread levers can't work yet (MEASURED) + redesign proposal docs/DESIGN-keep-teach.md
- PRIDE had no causal path to tech: a.ltm is read only by grief, feud rumination and opt-in STORY.
  r75 was a mis-designed test (mine).
- APPR bug (parked code): spearfish experience was shared on every catch, not just spear catches.
- Carrier probe (docs/panels/carrier_probe.json): 17/18 experience-gated losses are hairline dips of
  the pooled total (3/4, 13/14, 54-59/60) with practitioners still alive. Only volcanic21 t4968 is a
  real die-off (fishers 28/25/17 died). Loss "drama" today is mostly threshold churn.
- Proposal: (1) hysteresis keeping (keep while pool >= half the bar), (2) real-life apprenticeship
  (most skilled liked teacher, gap-scaled, capped, lasting pairing), (3) episodic memory stays mood-only.
  Awaiting Dyl on the drama trade-off and the primary metric.

## r77 — KEEP (flag nokeep): keeping a skill takes half what learning it took (Dyl chose: half bar)
- art.js loreDerive gains `held`; an already-held tech's experience bars are halved. Main passes
  store.techs when KEEP. Monotone: can only keep more for the same inputs. No new fields, no r() draws.
- Smoke: nokeep 3/3 byte-MATCH vs ab_rem B. Diagnostics (alpine3, wetland3): every KEEP loss of an
  experience tech is a real collapse (pool under half) or a prerequisite cascade; wetland3 survives
  (0 -> 3 alive). alpine3 ends with fewer techs after a harsher die-off (21 -> 7): divergence, not a bug.
- Panel: A nokeep vs B default -> ab_keep.json. Pre-registered (design fix, Dyl-ordered): no
  significant harm to alive, extinctions or techs. Losses reported, not judged (they fall by design).
- Then r78 APPRENTICESHIP v2 (real-life, see DESIGN-keep-teach.md). Dyl chose BOTH yardsticks:
  primary = experience held by survivors right after a die-off; second check = harsher worlds.
- r78 code landed opt-in (AGON_P.appr2): apprLearn at hunt/fish/spearfish/gather sites; old APPR's
  spearfish share now fires only on spear catches. Smoke: nokeep + appr2 off 2/2 byte-MATCH vs ab_rem B.

## r77 verdict — KEEP SHIPS (default-on); NEW REFERENCE ab_keep.json arm B
- Inertness 24/24 byte-MATCH vs ab_rem B (desert21 arm A crashed on an out-of-memory page timeout
  while a smoke ran alongside; rerun alone and patched; 0 errors after).
- Bar met (no significant harm): alive +0.17 ns, techs +0.04 ns, extinctions 3 -> 2 (wetland3 rescued,
  0 -> 3 alive; McNemar p=1.0). Losses 39 -> 32, regains 19 -> 13 (fewer losses to regain).
- Losses fell less than the probe's 18 -> 1 suggested: that probe counted only experience-gated
  losses; know-how (pattern) losses and prerequisite cascades are untouched by KEEP, as designed.
- Lesson: never run a smoke alongside a 4-page panel on this 8 GB box (OOM killed 3 pages).

## r78 — APPRENTICESHIP v2 panels (pre-registered before launch)
- Smoke (4 worlds, KEEP vs KEEP+appr2): pairings form everywhere (5-20 colonists with a teacher at
  the end), 0 page errors. Log counts undercount (500-event ring). Retention mixed on 4 worlds.
- PRIMARY (Dyl: "skill left after deaths"): when a colonist holding >=10% of a skill's pooled
  experience (hunt, fish, spearfish, gather) dies, the share of that pool survivors still hold
  right after; per-world mean (`ret`). Bar: B > A (intended direction), paired over worlds with
  events in both arms. Guards: alive, techs, extinctions not significantly worse.
- SECOND CHECK (Dyl: harsher worlds): same 24 worlds at 12000 ticks (more die-offs and losses);
  report losses and ret; guards as above.
- Arms: A default (KEEP) must hash-match ab_keep B; B appr2:1. Runs sequential, Semaphore(4), nothing
  else alongside (r77 OOM lesson). Outputs ab_appr2.json, ab_appr2_long.json.

## r78 verdict — APPRENTICESHIP v2 PASSES the 6000-tick bar (flip to default after r78b)
- Inertness 24/24 byte-MATCH vs ab_keep B; 0 errors.
- PRIMARY (survivors' share of a skill after a skilled death): 0.734 -> 0.774, d=+0.040, t=+1.66 (ns),
  up in 14/24. Intended direction: bar met (direction, not significance, per the mechanism-round bar).
- Guards: alive +0.62 ns; extinctions 2 -> 0 (alpine21 0 -> 6, forest3 0 -> 1; McNemar p=0.50);
  techs -1.29 (t=-1.53, ns) — a LEAN to watch in r78b. Losses 32 -> 25.
- First spread lever to lower losses (v1 APPR: 39 -> 46). Difference: v2 copies only toward a better,
  liked teacher and never past them, so it builds successors instead of inflating the pool.
- Next: r78b 12000-tick check (same arms). If no significant harm there, flip to opt-out (noappr2).

## r78b verdict — APPRENTICESHIP v2 SHIPS (default-on, opt out with noappr2); NEW REFERENCE ab_appr2.json arm B
- 12000-tick check, same 24 worlds (two seed halves run serially; 3 runs OOM-crashed and were rerun
  alone; 0 errors after). File: docs/panels/ab_appr2_long.json.
- PRIMARY ret: 0.740 -> 0.781, d=+0.041, t=+2.52 SIGNIFICANT (6000 ticks: +0.040, t=+1.66).
- Extinctions 3 -> 0 (rescued forest3, wetland3, alpine21; killed none). Alive +1.96 ns.
  Survived +733 ticks ns. Losses 60 -> 45 (d=-0.63/world ns). Regains +0.25 ns.
- Techs +1.21 ns: the r78 6000-tick lean (-1.29) reversed at 12000 ticks. Not harm.
- Flip verified: noappr2 2/2 byte-MATCH ab_keep B; default 2/2 byte-MATCH ab_appr2 B.
- Lesson: 12000-tick pages need ~1.4 GB each; Semaphore(4) on 8 GB still OOMs occasionally. Use 3.

## r79 — RECIPE KNOWLEDGE: RARE (flag norare) — "pass on what would otherwise be lost"
- Probe v2 (docs/panels/recipe_probe_v2.json; v1 compared tick-to-tick while derivation runs every
  4 ticks, so it saw no recipe deaths — my error): 6/25 losses = a recipe dying with its ONLY holder;
  in every case only one person EVER held it and it was never marked down (a lone cook, 4641 ticks).
- Teaching picked a random recipe the learner lacked, blind to rarity; idle-next-to-someone is ~4% of
  colonist time, so teaching rarely reached rare recipes.
- RARE: (1) teaching and marking weight each recipe by 1/(living holders); (2) the evening fire
  (tick%50==23): the rarest useful recipe in the circle is shown by a holder to the circle member who
  lacks it and likes them most; sticks with p=0.5*intel. Bubble is display-only.
- Smoke: norare 2/2 byte-MATCH ab_appr2 B. Single-holder recipe share 0.55->0.15 (jungle3, losses
  8->0), 0.47->0.28, 0.33->0.05. ALIVE LOWER in 3/3 (7->5, 6->0 alpine21, 24->9): flagged, panel decides.
- PRE-REGISTERED: PRIMARY single-holder recipe share (`solo`, every 100 ticks) DOWN. Guards: alive,
  techs, extinctions not significantly worse. A norare must match ab_appr2 B. Output ab_rare.json.
- r79 REDESIGN before any panel (Dyl, 21:41: "recipe sharing should come from agents' decisions").
  The first version read the TRUE global holder count and ran a colony-level evening event: neither
  is something a colonist could know or choose. Removed both. Now each colonist keeps a private
  memory a.kw (who they have SEEN know each recipe: taught, been taught, watched discover) and
  decides from it: whether (0.02 + 0.05*kind + 0.04*sociable, x2 if they believe they alone know
  something, x3 by the evening fire when fed and watered), what (the recipe they believe fewest know)
  and whom (the warmest nearby person they don't believe knows it). Marking uses the same beliefs.
- Smoke v2: norare 2/2 byte-MATCH ab_appr2 B. Single-holder share 0.55->0.11 (jungle3: losses 8->0,
  alive 7->9), 0.47->0.35 (alpine21: extinct, as in v1; knife-edge world), 0.33->0.12 (wetland21:
  alive 24->18). Same pre-registered bar and arms as above.

## r79 verdict — RARE (agent-decided recipe sharing) SHIPS default-on (opt out: norare); NEW REFERENCE ab_rare.json B
- Inertness 24/24 byte-MATCH vs ab_appr2 B; 0 errors.
- PRIMARY single-holder recipe share 0.192 -> 0.107, d=-0.085, t=-3.47 SIGNIFICANT, down in 20/24.
- Guards: alive +0.42 ns, techs +1.17 ns, extinctions 0 -> 1 (alpine21 6 -> 0, the brutal-freeze
  knife-edge world; McNemar p=1.0). Peak -0.62 ns. Losses 25 -> 28 ns (raw count, more techs held).
- Skill-after-death score unchanged (-0.005 ns): RARE spreads recipes, not experience, as designed.
- Watch: alpine21 died in the smoke and the panel; it has flipped dead/alive across many rounds.

## UI Phase 3 (part 1) — carved tech pictographs (render-only)
- Dyl chose: Knowledge as a DISCOVERY TIMELINE (tokens in the order learned; lost techs as cracked
  tokens at the tick lost) and HAND-DRAWN SVG icons.
- 34 pictographs drawn on the 20x20 grid (art.js TECHICON, exported as A.techIcon; covers every
  TECH key). Two review rounds on the hide palette: round 1 failed 5 for reading as app icons
  (binding = close X, cooking = cart, storage = trash can, carpentry = forward arrow, wheelwork =
  water power twin); round 2 redrawn, no blockers. Sheets: docs/chrome-candidates/icons_sheet.png, fix.png.
- Inertness: default 2/2 byte-MATCH ab_rare B.
- Next: a permanent discovery/loss record (s.events caps at 500 and drops early discoveries; new
  top-level s.techHist outside the hash, nothing in the sim reads it), then the timeline panel.

## UI Phase 3 (part 2) — Knowledge DISCOVERY TIMELINE (render + one inert record)
- Knowledge tab is now carved tokens down one line in learned order (Year/season/day); a lost tech is
  a cracked, darkened token ("Shelter — forgotten") at the moment lost; a later return reads
  "found again". Techs known with no record head the line ("Known from the start"). Within reach:
  dashed outline tokens with a signs bar (and an understanding bar for tier 2+); full descriptions
  moved to hover tooltips. Fog line closes the list. Screenshots: docs/chrome-candidates/phase3_*.png.
- New top-level s.techHist: every discovery/loss from the log, permanent (the 500-entry s.events
  ring dropped early discoveries). Outside agents/store; nothing in the sim reads it.
- BUG FIXED (pre-existing): s.events was never cleared on a world change, so a new world's Chronicle
  and Knowledge picked up the old world's entries once its clock passed theirs. s.events and
  s.techHist are now tagged with s.evWid (biome:wseed) and restart on a new world.
- BUG FIXED (pre-existing): Knowledge "signs" counted store.know (every recipe ever found), so a dead
  keeper's recipe read as a sign in hand ("Shaping signs 2/1" while not known). Now counts living
  colonists' know plus marks while markmaking is held, as the sim does.
- Inertness: fresh-page default 3/3 byte-MATCH ab_rare B (highlands21, temperate21, wetland3).
- FOUND, NOT FIXED (pre-existing, confirmed on the pre-change build): loading a second world in the
  same page diverges from that world loaded fresh (highlands21 after 300 ticks of temperate21 does not
  hash-match). Something module-level carries across worlds (candidates: window.__HARV/AGON_LOG-style
  globals, cached closures). Players who switch worlds get a different run. Needs its own round.
- Remaining Phase 3: Structures panel (Works tab exists; spec asks rooms, builder credits, timeline).

## UI Phase 3 (part 3) — Structures panel (render + one inert record). UI PHASE 3 COMPLETE.
- Works tab -> "Structures" (the tab had no panel title before). Carved tiles: walls, doors, floors,
  rooms (E.NROOM), roofs. Colony-built walls by material plus "older" walls (map walls the colony did
  not raise), and the material in use now. Building now: sites with builder NAME and progress.
  Builders: credits by name, † for the dead (the old tab showed raw ids like A01). Recent building:
  newest first, grouped by day and builder ("Kuzamo finished 2 dry stone sections").
- New top-level s.buildHist: each finished segment (tick, key, wall material in force, site owner) and
  each segment that came down; one world (evWid); capped 3000; nothing in the sim reads it.
- Honesty fix found while building it: store.built holds 62 finished segments but only 45 stand as
  walls (17 became doors or openings), so the first draft said "62 colony-built" with 61 walls
  standing. Wall counts now come only from segments that are walls now; history says "sections".
- Inertness: fresh-page temperate21 byte-MATCH ab_rare B. Screenshots docs/chrome-candidates/phase3_structures_*.png.
- Next UI: Phase 4 (Ecology panel, overlay picker, relationship beams, remaining event grammar).
  Open bug from part 2: second world in the same page diverges from a fresh load.

## UI Phase 4 (part 1) — Ecology panel (render-only; design-guide pass)
- Wildlife tab -> "Ecology". Problems fixed: unicode-block sparklines rendered as misaligned blobs;
  hunter bars in red (blood is crisis-only per spec); two redundant bars per species; "Dwindling"
  summary truncated; no predation view; fish bars red/blue as decoration; herd line truncated.
- Now: one aligned bone-ink curve per species (own scale for shape; live count + trend beside it;
  3-sample average — counts of 0-7 otherwise read as step noise; heavier smoothing rejected as
  dishonest), grouped by food-web level with ember headers. Dwindling species: ember curve plus a
  "DWINDLING" word tag under the name (never colour alone). "Recent hunts" feed (last 6 "X brings
  down a Y" lines, pack hunts kept). Remaining rows (soil, rivers, sea, herd, born/died) in muted ink.
- Inertness: fresh-page temperate21 byte-MATCH ab_rare B. Screenshots docs/chrome-candidates/phase4_ecology_*.png.
- Design rules applied (record): semantic colours never decorate; any colour state also carries a word;
  small multiples share an x origin and width; numbers right-aligned with tabular figures.
- Next Phase 4: overlay picker (fertility, shelter/roof, warmth, territory), relationship beams on
  Inspector Bonds hover, remaining event grammar (repelled-attack recoil, defection walk-out).

## UI Phase 4 (part 2) — map layer picker (render-only)
- Lives in the Map panel under the minimap (first draft sat above the bottom-left taskbar; the
  Inspector covers that corner whenever a colonist is selected). Six chips in a 3x2 grid: Off,
  Height (the existing topology view; the Tools button still works and stays in sync), Soil,
  Shelter, Warmth, Range. A one-line legend in words under the chips.
- Layers (one cached SVG in tile units, rebuilt only when inputs change): Soil = bone dots sized by
  the map's fertility field (green tint was invisible on grass; dots read on any ground). Shelter =
  floor tiles pale, roofed tiles bright. Warmth = the hearth's 3-tile zone in amber once firecraft
  is known; wildfires in blood red (the one crisis colour). Range = our camp pale, rival camps as
  dashed 6-tile rings, predator dens as dotted 8-tile rings (the sim's den home advantage).
- Verified: layer aligns with world tiles (a colonist at tile 33,12 renders exactly where the layer
  puts that tile); toggling all four layers mid-run leaves temperate21 byte-MATCH ab_rare B.
- CSS bug found: `font: 600 12px/1 inherit` is invalid (a shorthand cannot take `inherit` as the
  family), so the browser drops the whole rule. Fixed in the new chips (separate properties); one
  pre-existing instance remains in the taskbar CSS — logged, not changed this round.
- Screenshots: docs/chrome-candidates/phase4_layers_*.png.
- Next Phase 4: relationship beams on Inspector Bonds hover; event grammar (repelled-attack recoil,
  defection walk-out).

## UI Phase 4 (part 3) — Bonds in the Inspector + relationship lines (render-only)
- The Inspector had no Bonds view (Phase 2 planned "Inspector v2, Bonds tab first"; only the Chronicle
  shipped). New Bonds section above Orders: the selected colonist's top 3 warm ties (warmth >= 0.4) and
  top 2 cold ones (< 0), each with a word: close (>= 1.5), friendly, wary, feud (<= -1). Reads a.relc.
- "Show on map" draws lines from the colonist to each tie: warm = solid moss, cold = dashed (feud in
  blood red, wary muted), width by strength, ring at the far end. Pattern and word carry the meaning,
  not colour alone. Toggle state s.beams is UI state; nothing in the sim reads it.
- Verified: temperate21 byte-MATCH ab_rare B with lines on mid-run (6000 ticks total). The cold-line
  screenshot uses a hand-set feud in a throwaway page (no living colonist had a cold tie at t3000);
  that page was not used for any hash check.
- Test lessons: camera follow needs zoom > 1 and live frames, so screenshots now fit the whole
  80x25-tile world in a 3100px viewport and crop; selection is never -1 in the game (a test that set
  it caused the only page error seen).
- Screenshots: docs/chrome-candidates/phase4_bonds_*.png.
- Remaining Phase 4: event grammar (repelled-attack recoil, defection walk-out). Repelled attacks
  are not in state today (spec: "currently invisible in state") — a sim-side marker, so it needs
  its own panel-tested round, not render-only.

## UI Phase 4 (part 4) — event grammar: repelled-attack recoil + defection walk-out. UI PHASE 4 COMPLETE.
- REPELLED ATTACK (was invisible in state): in the predator branch, when prey defence wins (dfn > 0.4
  and the defence roll), the code only drained the predator and rested it. Now it also writes render-only
  markers on the two ANIMALS (p.rep/p.repD on the predator, prey.rpl/rplD on the prey) — no r() draw,
  agents and store untouched. Render: predator plays ag-crecoil (thrown back away from the prey, stagger,
  settle; art.js keyframes), prey plays ag-cbrace toward it. Measured live: at 283 ms the lion is displaced
  (-8.5, +5.4) px, away from the elephant that repelled it. Frequency per 6000 ticks: 0 (cold/rock biomes)
  to 81 (savanna21). Animations freeze while the game is paused, like every animation.
- DEFECTION WALK-OUT: render-only, from the "defects to" log line. For 50 ticks the defector carries
  "leaving for <camp>" in ember (independent of the opt-in action captions) and a dashed trail in the
  rival's colour runs from our hearth to them, both fading. The spec's "pause and look back" would change
  movement (a sim change) and was left out. Screenshot docs/chrome-candidates/phase4_walkout.png (jungle3,
  A02 Hinoash -> Redhollow at t2949).
- INERTNESS: all 24 worlds byte-MATCH ab_rare B on the build with both changes (docs/panels/defect_scan.json;
  run serially at 2 pages after a 3-page scan OOM-crashed and, because its output was piped through tail,
  lost every result — scans now log each world as it finishes).
- FINDING (needs its own round): grudges have nearly vanished. In 23/24 worlds no living colonist EVER holds
  a negative warmth (worst grudge sum 0); only jungle3 does (down to -5.93), and it is the only world with
  defections (2). r57 measured defections in desert21 and grassland3; today both have none. Feuds drive
  defection, rivalry and the cold half of the new Bonds view, so something since r57 (candidates: the
  knowledge-spread, REM "feel" pass that softens unruminated negative warmth, apprenticeship warmth gates)
  has suppressed them. Next: instrument where negative warmth is created and decayed, find the round that
  removed it, decide with Dyl whether that is intended.

## r80 — GRUDGE (flag nogrudge): everyday resentment (Dyl: "make sure grudges and negative feelings can still occur")
- DIAGNOSIS (4-world probe, default vs norem): warmth only ever ROSE (proximity, scaled by similarity,
  even opposites at 30%); the only cold source was in-colony violence (0 hits in 3/4 worlds) plus
  0.02 wall friction too small to register. REM was not the cause (norem also 0 grudges). 23/24
  worlds had no negative warmth; my earlier REM suspicion was wrong.
- Dyl chose ALL sources, emergent: affront(victim, culprit, size) -> frustration a.fru (own value: a.ang
  is the between-groups anger that drives raids) + resentment (relc down), scaled by temperament
  (0.6 + 0.8*aggression - 0.5*patience). Sources: (1) clashing natures: awake within 2 tiles of someone
  with similarity < 0.35 while stressed > 0.5, time grates instead of warming; (2) food: eating from a
  store at <= 2 in front of hungry (sat < 0.25), food-less colonists within 3 (0.15 if it was the last);
  (3) let down: bitten while alone with awake adults 3-6 tiles away who did not come; (4) wall friction
  via affront (0.05). REM: a feud memory's salience now grows with the day's hurt (0.45 + min(0.45,
  3*drop)), so big or repeated hurts are dwelt on and kept; small slights still soften overnight.
- Smoke: nogrudge 2/2 byte-MATCH ab_rare B. ON: negative ties 22-52 on average (was 0); grassland3 deepens
  to -1.98 with 1 defection, jungle3 2 defections, desert21/temperate21 stay mild. Alive swings by world
  (grassland3 22->14, temperate21 15->23) — panel decides.
- Bugs hit while building (mine): a flag defined in a block-scoped preamble; a // comment mid-line that
  commented out an else-branch (page failed to load).
- PRE-REGISTERED: PRIMARY worlds where any colonist ever holds a grudge <= -0.5 (gMin) RISE from the
  baseline; mechanism metric mean negative ties (gNeg). Guards: alive, techs, extinctions not
  significantly worse. A nogrudge must hash-match ab_rare B. Output ab_grudge.json.
- Next r81: defection as each colonist's own decision (stay / join a known group / leave alone).

## r81 — DEF2 defection as a decision (code landed OPT-IN as AGON_P.def2; untested, r80 panel still running)
- Dyl: defection from real decisions for real reasons; sometimes alone, likely if anti-social; Dyl chose
  all loner fates (alone for good, return home, found a group).
- Each evening (tick%50==26) an adult weighs push = 0.5*min(3, grudges toward camp-mates) + 0.6*frustration
  + 0.5*(hungry evenings/5) against pull = 0.35*min(4, warm ties) + 0.3*sociability; resolve = wanting to
  go on 3 evenings. Destination by appeal: a group they have MET (seen a member within 6 tiles; +0.6 if
  someone there is liked) or ALONE (1.2*(0.5 - sociability) + 0.3*grudges, +1 if no group known). A loner
  is a group of one (fac >= 100) at a dry spot near water >= 12 from camp, >= 10 from rival camps, >= 8
  from other huts; uses the rival home/warmth/forage behaviour. Loners return home on lasting hunger with
  faded grudges and frustration. A loner's hut is a group others can meet and join. Old FISS rule runs
  when DEF2 is off. Name lookups guarded for loners ("living alone").
- Next: smoke (def2 off must byte-match), then panel A '' vs B 'def2:1' on top of the r80 verdict.

## r80 verdict — GRUDGE SHIPS (default-on; opt out nogrudge); NEW REFERENCE ab_grudge.json B
- Inertness 24/24 byte-MATCH vs ab_rare B; 0 errors.
- PRIMARY worlds with a grudge <= -0.5: 1 -> 3 (forest3 -0.65, grassland3 -1.95, jungle3 -2.00). Met.
- Mechanism: mean negative ties per sample 0.07 -> 20.08: everyday dislike now exists everywhere; deep
  grudges stay uncommon (big or repeated hurts only), which matches the design.
- Guards: alive -0.33 ns, techs +0.50 ns, extinctions 1 -> 1 (no discordants). Losses 28 -> 23.
  Regained -0.38 (t=-2.58, significant) follows from fewer losses to regain.

## r82 — SL: learned social behaviour (code landed OPT-IN as AGON_P.sl; smoke pending r81 panel)
- Dyl (17:34): "real social behavior from MARL and intelligent agent techniques in a reduced and less
  emergent way [than] Agon: Eos"; choices "stochastic ... but still some rules so it doesn't get too
  out of hand"; learn share/help/work/leave "and many more things"; gossip weighted by trust.
- Reduced Eos: one small learner PER colonist (no shared brain); survival-grounded reward; personality
  as genetic prior; intel gene as learning rate (no plasticity gene exists). a.sl[choice][context] =
  action values; a.tr[id] = [helped, refused] private trust model (opponent modelling); softmax choice
  (tau 0.25) over values using the seeded RNG (stochastic per playthrough, repeatable per test seed).
- Choice 1 wired: SHARE OR KEEP. The asker picks whom to ask (softmax over own trust and walk, 40-tick
  re-ask cooldown); the giver decides from context (own hunger, trust in asker, warmth). Guard: no giving
  below 30% fullness or under 2 berries. Rewards: immediate cost of sharing scales with own hunger;
  reciprocity credit when the other later helps (+1 for past share) or refuses (-0.6 for past share).
  Refusal: asker's trust drops, frustration via affront (r80). Gossip every 10 ticks between awake
  colonists within 2 tiles, weighted by the listener's trust in the speaker. AGON_P.slfrozen = ablation.
- Bug avoided: gossip runs before cheb is defined; inline distance used.
- Next rounds: help in danger (r83), work or shirk (r84), stay or leave (r85) on the same framework.

## Direction set 2026-12-01 (Dyl) — real social behaviour from learning, agent-planned building, many ways to make things
- Dyl asked whether there is "real AI". Answer recorded: default colonists are rule-based agents; an
  optional LLM mode exists (OpenAI-compatible, off by default); nothing learns. "Plays out exactly as
  before" = seeded replay used for inertness checks, not scripting.
- Dyl's gaps, confirmed in code: walls are built segment by segment but from a FIXED per-world
  blueprint (contradicts his earlier ruling that shelter must come from agents' own planning); items
  are fixed templates (5 weapons, 4 armour, 5 clothing; only materials vary); 34 fixed techs.
- Decisions: social learning + reputation FIRST; learning live in browser then offline brains; no LLM.
- Plan: docs/DESIGN-social-learning.md (S1 reputation beliefs, S2 learned social choices, S3 emergence
  checks + gossip, S4 offline brains; then agent-planned building, then combinatorial making).

## Build fix + r81 ship + r82b PNEED (opt-in) — 2026-12-01 18:20
- BUILD WAS BROKEN since 800f9aa ("r82 code: learned social behaviour ... opt-in sl"): that commit declared
  `const SL` (its flag) in advance(), which already declares the soil-life `SL` later in the same scope, so
  the page threw "Identifier 'SL' has already been declared" and never loaded. Every build from 800f9aa to
  62471dc was broken; the viewer delivered at 598482b predates it and works. Fix: the flag is renamed SLON
  on its 9 lines; nothing else in that work changed. NOTE: 800f9aa was written by a parallel session on this
  branch (it cites Dyl messages this session never received). Two sessions editing one branch is a risk.
- r81 DEF2 verdict (panel ab_def2.json, A old rule vs B def2): no harm (alive +0.75 ns, techs +0.21 ns,
  extinctions 1 = 1), but the decision rarely fires (most worlds identical). Shipped default-on (opt out
  nodef2) as a Dyl-ordered feature; recorded honestly as "real reasons, rarely acted on".
- r82b PNEED (Dyl: eat/drink/sleep/flee should depend on personality without cutting survival much):
  prudence sets the travel-time safety margin 12-20 ticks (was 16) and meal fullness 0.55-0.65 (was 0.6);
  curiosity minus patience moves the sleep-pressure trigger 0.63-0.87 (was 0.75); fleeing already scales
  with bravery (r56). Bounded inside the old floors/caps; reflexes untouched. OPT-IN (pneed) until smoke
  and panel. Smoke was blocked by the broken build.
- Next (Dyl 18:14): test personal-layer designs A-D for replacing hard-coded survival triggers with
  learned ones (Python learner + headless game).
