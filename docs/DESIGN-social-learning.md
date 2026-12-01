# Social learning and reputation (plan, 2026-12-01)

Dyl's direction: "there should be real social behaviour from MARL and intelligent-agent techniques,
in a reduced and less emergent way than Agon: Eos." Some rules are fine. Decisions taken:
- First layer: social learning + reputation (before agent-planned building and combinatorial crafting).
- Learning: live in the browser first; offline-trained starting brains later ("both").
- Model-free for now (no LLM); dialogue stays a later round.

## What exists today (measured from code, not assumed)
- Colonists are rule-based agents. Social behaviour is hand-tuned formulas over warmth `relc`
  (proximity warming, r80 affronts, teaching weights, crews, r81 defection). Nothing learns.
- All randomness comes from one seeded generator, so a world replays exactly. This is what makes
  the byte-hash inertness checks and paired 24-world panels possible. Learning must keep it.

## Principles
- Per-individual learners (no shared brain; Eos ruled a shared brain a test-bed condition only).
- Rules keep the body (move, eat, drink, sleep, path). Learning owns a SMALL set of social choices.
- Rules give guidance as PRIORS: each learner starts from its personality, then experience moves it.
- A colonist uses only what it observed. Reputation is a belief, not a lookup of the truth.
- All learning draws from the seeded generator: runs stay repeatable and panels stay valid.

## Phases
### S1 Reputation beliefs (intelligent-agent belief state)
Each colonist keeps, per partner it has dealt with, counts of cooperative and uncooperative acts
it saw done TO ITSELF: shared food with me / refused while holding plenty; came to help in a fight /
left me alone; taught me / was asked and did not; worked well beside me / clashed. Trust =
(coop + 1) / (coop + defect + 2) (Beta-posterior mean). Nothing decides from it yet.
Measure: does trust differentiate partners (spread across a colonist's partners), and does it agree
with warmth? Render-only on the Bonds panel ("trusts / wary of").

### S2 Learned social choices (live, in-browser)
Decision points that already exist become choices made by a per-colonist learner:
SHARE (a hungry neighbour asks), HELP (a neighbour is attacked within reach), TEACH (existing will),
JOIN a crew (existing crewQ), LEAVE (r81). Each is a contextual bandit / small tabular value table
over a few coarse features: trust in the partner, own need, warmth, outcome of the last dealing.
Reward: change in the colonist's own wellbeing over the next day plus what came back from that
partner (reciprocity), weighted by its prosocial trait. Initial values come from personality (the
rules-as-guidance). Exploration via the seeded generator.
Pre-register per decision point: PRIMARY reciprocity (correlation between help given and help
received per pair rises); guards alive, techs, extinctions not significantly worse.

### S3 Reciprocity, exclusion, coalitions (emergence checks, no new mechanics)
Measure whether tit-for-tat-like pairs form, whether colonists who refuse get refused (exclusion),
and whether reputation spreads by gossip through the existing teaching channel (a told story about
someone shifts the listener's belief, discounted). Gossip is the one possible addition here.

### S4 Offline starting brains (Eos-style)
Export decision logs (state, choice, reward) from panel runs; train in Python; load the result as
JSON priors for founders. Compared against personality-only priors in a panel.

## Later layers (queued, Dyl-ordered)
- Agent-planned building: walls raised one at a time where a colonist feels a need (wind on its bed,
  a predator's approach, an exposed store); rooms only when walls close a loop (NROOM already exists).
  Replaces the fixed per-world blueprint.
- Combinatorial making: items as compositions of functions (point, edge, mass, binding, handle) over
  material properties via the existing interaction layer; colonists invent methods, physics-like rules
  say what works, and working methods spread through teaching. Replaces fixed templates.

## Not doing (now)
- No shared brain; no LLM; no deep networks in the browser.
- No learning for movement or basic needs.
