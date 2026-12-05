# Keeping, apprenticeship, relearning — design iteration (r77 proposal)

Goal (Dyl): apprenticeship and memory that work like real life, simplified.

Criteria
- C1 every rule maps to a named real-life feature
- C2 every rule has a code path to what it claims to affect
- C3 emergent: pairing comes from proximity, warmth and skill gap, never assignment
- C4 at most 3 rules per feature, few new numbers
- C5 a pre-registered primary the feature directly moves, not confounded by success; byte-inert when off
- C6 discovery pace unchanged when on

Round 1 (v1: gap-scaled apprenticeship + skill rust)
- BLOCKER C2: experience is a colony pool (sum of living work counters, Main 7646; LORE ev pats).
  Copying skill only inflates the pool; no notion of "who knows how". Explains APPR techs+ and losses+.
- BLOCKER C2: episodic memories (a.ltm) are read only by grief, feud rumination and opt-in STORY (6710).
  PRIDE had no path to tech. r75 was a mis-designed test.
- MAJOR C1: APPR fed anyone within 2 tiles, including people better than the hunter; spearfish
  experience shared on every catch (apprShare outside the if — bug).
- MAJOR C1: skill rust contradicts real procedural memory (durable) and r71a (churn already high).

Round 2 (v2: split discovery from keeping)
- Discovery stays pooled (colony works it out together) -> pace unchanged (C6).
- Keeping becomes personal: the top contributor at discovery is the first KNOWER; anyone whose own
  experience reaches half the threshold becomes a knower; the tech stays while a knower lives.
- Apprenticeship: a non-knower who likes a knower (warmth > 0) and is within 2 tiles when the knower
  does the task gains experience scaled by the gap, never past the knower's own; reaching the bar
  makes them a knower (who can then teach: chains).
- Relearning: anyone who had practised the skill while the colony knew it keeps a trace; while one
  such person lives, rediscovery needs half the pool.
- MAJOR C5: "pool OR knower" keeps strictly more than today -> losses fall by construction. Cannot be
  judged on losses. Fix: R1 is a realism fix judged on harm only; apprenticeship judged on a hazard
  metric WITH keeping on in both arms.
- MAJOR C5: raw loss count confounded with techs held. Fix: primary = loss hazard (losses per 1000
  tech-ticks held) + mechanism metric (knowers per held tech).
- MINOR C5: new agent fields would break byte-inertness. Fix: create fields only when the flag is on.

Round 3 — no blockers or majors. Stop.
Open: carrier bar = half the threshold is a judgment call; the probe decides whether keeping matters
(are skilled survivors alive at today's losses?).

Round 4 (data: carrier_probe.json, 24 worlds, current default, 18 experience-gated losses)
- BLOCKER for v2: losses are NOT "the expert died". 17/18 are hairline dips: the pool sits one step
  under the bar (footwork 3/4, tactics 13/14, binding 54-59/60) while plenty of practitioners live
  (binding: 4-14 survivors with experience). The most skilled survivor is under half the bar in 13/18,
  so a per-person "knower" rule keeps only 5/18 and fails binding (spread thin, no single master).
- The one loss that looks real: volcanic21 t4968 spearfishing: the three fishers (28, 25, 17) died,
  survivors had 1 between them.
- v3 KEEPING = hysteresis: a known tech stays while the living pool is at least HALF the discovery
  bar. Real life: forgetting is slower than learning; a practice survives while people still do it.
  On the probe this keeps 17/18 and loses exactly the volcanic21 die-off. One rule, pooled, no fields.
- v3 APPRENTICESHIP: learner copies the most skilled person they like (prestige + warmth), only while
  nearby when that person does the task; gain scales with the gap and never passes the teacher; the
  pairing lasts until the gap closes or the teacher dies (logged: "X apprentices under Y"). Spearfish
  share only on spear catches. Under hysteresis this targets the real loss: novices left after a
  die-off. Grounding: Henrich 2004 (skill loss when learners lose skilled models; contested by Read 2006).
- v3 MEMORY: hysteresis is the skill-memory rule. Episodic memories stay mood-only (no tech claim).
  Relearning savings deferred: with hysteresis, regains matter far less.
- MAJOR C5 (still open): with hysteresis only ~1-3 experience losses remain per 24 worlds -> a panel
  cannot judge apprenticeship on losses. Needs a mechanism primary (experience held by survivors right
  after a die-off) or a harsher panel. Decision for Dyl.

## Shipped (measured)
- r77 KEEP (half-bar keeping): no harm; extinctions 3 -> 2; losses 39 -> 32. Default-on.
- r78 APPRENTICESHIP v2: survivors' share of a skill after a skilled death +0.04 (significant at
  12000 ticks); extinctions 3 -> 0 at 12000 ticks; losses 60 -> 45. Default-on.
- Still open: know-how (recipe) losses when the last person who knew a recipe dies — KEEP and
  apprenticeship do not touch them. Episodic memory stays mood-only; stories (opt-in) are the
  candidate path for passing on know-how.
- r79 RARE (recipe knowledge, Dyl: "from agents' decisions"): each colonist remembers who they have
  seen know each recipe and decides from that memory whether, what and whom to teach (kindness,
  sociability, "only I know this", the evening fire). Single-holder recipes 19% -> 11% (significant).
  A first version that read global holder counts and ran a colony-level fire event was scrapped
  before testing: colonists cannot know those counts.
