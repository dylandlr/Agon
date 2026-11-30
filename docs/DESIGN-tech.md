# Agon technology — refined design (r62 ideation session)

**How might we** make technology in Agon arrive, spread, and die the way knowledge does in
a real band of people — earned by practice, paced by understanding, carried in heads and
things — while staying legible to an observer and measurable by panel?

Decided with Dyl (2026-11-24): discovery = **patterns + insight spend**; prereqs = **hard
DAG with the gaps fixed**; shelter = **windbreak → shack → house ladder** (EB1a); loss &
spread = **investigate before choosing** a mix of death-loss / rust / explicit teaching.

## Audit that framed the session (what is true today)

- Timber walls already require carpentry (`wallMatFor`), stone requires shaping, wattle is
  the floor material; wooden furniture is carpentry's unlock. Dyl's gating instinct was
  already satisfied here.
- `shelter` is already a discovered tech ("people sleep under the sky" until then) — but
  it has **no prerequisites**: a band with no shaping and no binding can raise a house.
- **Two half-systems coexist**: the TECH table declares an insight-research economy
  (per-node costs, "Emergent mode researches them with insight") that is dead code; the
  live system is the lore pattern-matcher (do things → per-person know + lived events →
  colony derivation). `store.insight` accrues and is never consumed.
- Windows ride free inside shelter's definition; the r62 carpentry render ladder is a
  patch, not a model.

## The refined model

### 1. Discovery: reachable, then paid (r63 "TECHPAY", flag `notechpay`; scope cut r66 "T1FREE", flag `not1free`)

**r66 amendment:** the payment economy applies to **tiers 2-3 only**. The r66 famine
investigation falsified the assumption below that payment never deadlocks a
survival-critical tech: on the four thin-margin worlds the stack had killed
(alpine21/forest3/tundra21/wetland3), payment-gating the tier-0/1 survival line both
delayed cooking past the winter-1 stock-up window and — the larger effect — deadlocked
its recovery after the first death wave (full re-pay from an insight pool nobody feeds
while starving, plus a sustained-reachability requirement where instant-fire catches one
pattern flicker; every TECHPAY-on arm ended with 2-6 techs, every TECHPAY-off arm with
5-10). Two within-economy fixes failed their smokes before the scope cut: PRESS
(crisis-directed payment — the trigger fires only during the famine, after the delays
mattered) and REPAY (lost techs keep paid progress — the lost patterns were never
re-lived, so there was nothing to re-fire). The principled reading: subsistence skills
(tiers 0-1: cooking, shelter, storage, bedding...) are practiced into existence, not
researched — a band that roasts meat knows cooking. Cumulative understanding (tier 2+:
carpentry, metalwork, kilning, medicine) keeps reachable-then-paid, which is what the
pacing knob was about anyway; the r63 halving of tier-0/1 costs was the design fighting
itself. Full evidence chain in TODO.md r66.

A tech **fires** when three things are true, in order:

1. **Reqs known** (hard DAG).
2. **Reachable**: its LORE patterns are met — the colony has lived the evidence
   (unchanged from today; this is the emergent heart and stays untouched).
3. **Paid**: the colony's insight pool has covered the node's cost. Insight drips into a
   reachable tech while agents keep practicing its domain; when paid, the tech fires,
   credited to the agent whose knowledge completed it.

Insight sources (revives the dead field): tinkering discoveries (novel combination found),
colony-first events, truce trades (+0.5 exists today), reading records (post-markmaking).
Pace comes from the existing per-node costs (tier 0 ≈ 6–14 … tier 3 ≈ 70–120), tuned on
2 worlds before the panel so tier-2 lands around year 2–3.

What this buys: a visible "almost there" state (the Knowledge panel's half-carved tokens
get a true fill value = paid/cost), a pacing knob that isn't a rate hack, and one coherent
system instead of a live one and a dead one.

### 2. Prerequisite fixes (r64 "DAGFIX", flag `nodagfix` — new discoverables move runs)

- `shelter.req = ['binding']` — walls are lashed and woven before they are anything else.
- `storage.req = ['binding']` — "woven baskets, lashed crates" says so itself.
- New node `openings` (tier 1, req `['shelter']`, low cost): **without it, window tiles in
  the plan render as solid wall — windows do not exist**. With it: the crude lashed
  opening (r62's barred-hole art becomes this unlock). Carpentry refines the look to the
  framed window (r62 ladder, rewired to `openings`+`carpentry`); a later `glazing`
  (tier 3, req kilning) adds glass.
- Complexity flagged honestly: the light-occlusion layers treat WINDOWS as light-passing
  statically; gating openings means occlusion must join campSig so solid-wall colonies
  are darker indoors until the tech lands. Scoped into r64, measured.
- Bedding keeps `req: []` (a pile of fur is nobody's technology).

### 3. Shelter ladder (EB1a, as specced in DESIGN-revamp EB0)

Windbreak/lean-to (binding only, brush+hide, reuses tent warmth plumbing) → `shelter`
unlocks the rough one-room shack sized to the band → carpentry+markmaking open the full
generated plan. Solo labor (BSOLO) and build duration (BUILDT) apply at every rung.

### 4. Loss & spread — investigation before commitment (Dyl: "a mix of all three?")

Questions the next measurement round answers before any of it ships:
- How often does last-carrier loss actually fire across the 24-world panel today, and is
  anything ever re-derived after being lost? (Panel script gains counters.)
- Rust prototype (sandbox flag): unpracticed, unanchored techs drain their *paid* insight
  back toward reachable — rust integrates with TECHPAY as an economy drain, never a
  binary forget. Measure whether it produces tension or just annoyance.
- Explicit teaching as part of the social arc (status r54 + warmth r55): a teach act
  copies patterns and grants insight; belongs with the relationship systems, measured
  there.
Decision gate: after the measurements, pick the mix with Dyl.

**MEASURED (r71a census, births-era default, 24 worlds):** 16/24 worlds lose at least one
tech; 47 losses, 26 re-derivations (55%). Losses cluster at the winter death waves.
Most-lost: footwork 9, openings 8, binding 7, cultivation 5. Recovery splits exactly on
the tier line: tier 0-1 mostly returns (pattern-fire remembering), tier 2 mostly never
does (metalwork 0/1, tactics 0/1, wells 1/2 — full re-pay + patterns is a high wall).
tundra3 lost SEVEN techs in one wave (t3644-3800) and recovered one — a dark age the sim
wrote itself. Data-backed read of the three mechanisms: death-loss WORKS as drama and
needs nothing; rust would add churn to a system already churning (16/24) — skip or
defer; TEACHING is where the headroom is — it spreads patterns across heads BEFORE the
wave (prevention), targets the single-carrier failure the census shows, and belongs to
the social arc (status r54 + warmth r55) as designed. Awaiting Dyl's call.

**MEASURED (r71-r75, four spread levers, all parked):** teaching (r71), stories (r73),
apprenticeship (r74) and proud hunt/fish memories (r75) each failed to lower the raw loss
count; all four moved it up (47->49, 39->52, 39->46, 46->50; none significant alone). The
raw loss count is confounded with success (more techs held = more to lose) and is noisy
(MDE 1.45/world vs mean ~1.9). No further spread lever until the loss yardstick is fixed.

## Assumptions to validate

- [ ] Insight flow at current rates can pay tier-2 costs by year 2–3 — tune on 2 worlds
      pre-panel, else costs/sources adjust.
- [ ] Pattern-reachable + payment never deadlocks a survival-critical tech (firecraft,
      shelter) on harsh worlds — panel watches time-to-shelter per biome.
- [ ] `openings` gating doesn't swing warmth (windows are wall tiles for coverage — no
      delta expected) and the indoor-light change reads as intended, not as a bug.

## Not doing (and why)

- **Per-person-only mastery** (no colony tech list): most emergent on paper, but it
  invalidates every panel metric, the whole reference chain, and the Knowledge panel
  design in one stroke. Revisit only if the paid-pool model proves too colony-flavored.
- **Soft prerequisites**: surprising paths aren't worth an observer being unable to
  reason about why a colony knows what it knows.
- **A research-points screen**: insight is never a spendable player resource; nobody
  commands research. It is colony understanding, visible only as progress on carved
  tokens.
- **Hotfixing shelter reqs outside a flagged round**: any new gate or node changes runs;
  everything here ships through the standard flag + 24-world panel + McNemar gate.

## Round order

1. r63 TECHPAY (economy; flag `notechpay`; panel chained on then-current reference)
2. r64 DAGFIX (`shelter`/`storage` reqs + `openings` node + light scope; flag `nodagfix`)
3. EB1a shack-first (after TECHPAY so shack gates read the real economy)
4. Loss/spread measurement round → decision gate → rust and/or teaching rounds
5. Knowledge panel (redesign Phase 3) consumes paid/cost fill for its carved tokens

## CREW — emergent build collaboration (designed r62c, implements after the BSOLO verdict)

Dyl's requirement: others can join a project and speed it up — or slow it down when the
teamwork is poor for believable reasons (personality clash) — through real agent
relations, skills and interests. Relationship-gated, NOT tech-gated: cooperation is social
reality, not a research unlock. (BSOLO's "one wall per agent" stays the primitive default;
CREW is the layer on top of it.)

Mechanics (flag `nocrew`, 24-world panel, chained on the then-current reference):
- **Joining is the joiner's choice.** An agent taking the build goal may work a CLAIMED
  segment instead of opening its own when: warmth toward the owner is positive (r55 relc),
  no grudge between them (r57), and their work identity leans build (r54 stScore share) or
  their industrious/gregarious dims favor company (PLEX p5/p1). No assignment, ever.
- **Team rate is a pair property**: helper contribution × teamK, where teamK rises with
  mutual warmth and build-xp complement, and FALLS with personality clash (opposed dims
  where |Δpers| is large on hot-tempered/solitary axes) and any standing grudge — below
  1.0 means the pair is SLOWER than the owner alone (tools in each other's way, arguments:
  voiced friction lines, log beats).
- **Bad teamwork feeds back**: a sustained sub-1.0 pairing decays warmth slightly and the
  helper tends to leave (choice re-evaluated per tick) — crews that don't work dissolve
  themselves. Good crews accrue the r55 adjacency warmth they already earn by standing
  together, so working teams bond — emergent, measurable.
- **Emergence measures for the panel**: do crews form along warmth lines more than chance
  (permutation test on pair warmth at join moments)? do clash-pairs dissolve faster? wall
  throughput and survival deltas; McNemar as always.
- **MEASURED (r68b, post-CREWF default):** 280 join moments across the 24 canonical
  worlds; mean warmth toward the chosen owner 0.3405 vs 0.2959 under the random-colonist
  null; one-sided permutation p = 0.0001 (10,000 draws). Crews form along warmth lines.
  Pair quality at join: mean 1.68, zero pairs under 1.0 — the join gate holds, so friction
  pairs arise only through later warmth decay, as designed. Caveat recorded honestly: the
  warmth bias is the join gate binding in practice (crewQ rises with warmth), so this
  verifies the system PRODUCES the social pattern in live worlds, not that joiners prefer
  friends beyond the coded gate. Clash-pair dissolution speed remains unmeasured.

## Glossary DAG (shipped r62c, render-only)

The full tech DAG is drawn in the Glossary's Tech tab: tiers as columns (serif ember
headers), prerequisite edges as rightward curves, each node carrying its reqs and insight
cost, with the techs THIS colony knows inked in ember (count in the legend). The glossary
is the observer's codex and shows the whole tree; the in-game Knowledge panel stays
fogged. This diagram is the first concrete artifact of the Knowledge panel's visual
language (carved tokens, ember = known) and will gain paid/cost fill when TECHPAY lands.
