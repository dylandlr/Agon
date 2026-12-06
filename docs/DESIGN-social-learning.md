# Social learning, personality and learned decisions (design v2, 2026-12-01)

Dyl's direction: real social behaviour from MARL and intelligent-agent techniques, "in a reduced and
less emergent way than Agon: Eos"; some rules are fine. Then: "need more in-depth social learning and
personality and learning-based decision making using RL and intelligent agent design."
Decisions taken: social learning + reputation first; learning live in the browser first, offline
starting brains later; model-free (no LLM) for now.

RL method choices follow Sutton & Barto (2nd ed.); chapter refs are given as S&B ch. N.

---------------------------------------------------------------------------------------------------
## 0. What exists today (from the code, not assumed)
- Colonists are rule-based agents. Social behaviour is hand-tuned formulas over warmth `relc`
  (proximity warming, r80 affronts, r79 teaching, r78 apprenticeship, r64 crews, r81 defection).
- Personality: 8 traits in [0,1]: 0 brave, 1 sociable, 2 curious, 3 patient, 4 aggressive,
  5 industrious, 6 kind, 7 prudent (pack size); `A.TRAITS` (e.g. Coward) shift them.
- Memory: REM sorts a daily diary into long-term memories (`a.ltm`) and softens unruminated grudges.
- Nothing learns. All randomness is one seeded generator; a world replays exactly, which is what
  makes inertness checks and paired 24-world panels work. Everything below keeps that property.

---------------------------------------------------------------------------------------------------
## 1. Agent architecture (intelligent-agent design: layered BDI)

Each colonist is a layered agent (reactive body under a deliberative social mind):

| Layer | Holds | Runs | Learned? |
|---|---|---|---|
| Body (reactive) | needs, injuries, position | every tick: eat, drink, sleep, flee, path | no (rules) |
| Beliefs | world facts it has seen; a model of each partner | updated on each observation | yes (counts) |
| Desires | drives with personality weights (survival, affiliation, status, competence, autonomy) | evaluated at decision points | weights fixed by personality |
| Intentions | at most 2 committed options (e.g. "apprentice under A07", "avoid A12", "leave") | persist until done, impossible, or reconsidered | option values learned |
| Social policy | the choice at each social decision point | event-triggered | yes (value learning) |

- Commitment (Bratman/BDI): an intention is reconsidered only on a trigger (new strong evidence,
  a need crisis, a daily review). How bold the reconsideration is depends on `patient`.
- Only observed information enters beliefs (partial observability, S&B ch. 17). No colonist reads
  the true state of another's mind.

---------------------------------------------------------------------------------------------------
## 2. Beliefs about others (theory of mind, level 1)

Per partner j, colonist i keeps a small model built ONLY from what i saw j do:
- Reputation counts per dilemma type d in {share, help, teach, work}: cooperations c_d and
  defections f_d, observed directly (done to i) or seen nearby (done to others, weight 0.5).
- Trust_d(j) = (c_d + 1) / (c_d + f_d + 2): a Beta-posterior mean, i.e. "how likely j is to
  cooperate with me in situation d". Overall trust = evidence-weighted mean over d.
- Partner response model: P(j reciprocates | i cooperated with j recently). This is level-1 theory
  of mind: i models j as an agent who responds to i, not as weather.
- Forgetting: counts decay with a constant rate (nonstationary partners; S&B ch. 2 constant alpha).
- Gossip (indirect reciprocity, image scoring): when k tells i about j (existing evening teaching/story
  channel), i adds k's report weighted by trust(k) x 0.3. Lies are not modelled in v1.

Warmth (`relc`) stays as the FEELING; reputation is the BELIEF. They can disagree (you can like
someone you do not trust), and the Bonds panel will show both.

---------------------------------------------------------------------------------------------------
## 3. Personality shapes HOW each colonist learns, not just where it starts

Each trait maps to a learning or reward parameter (all per-colonist, no shared brain):

| Trait | Learning role | Range |
|---|---|---|
| curious | exploration: epsilon (and optimistic initial values) | eps 0.02 .. 0.20 |
| patient | discount gamma (horizon) and intention commitment | gamma 0.80 .. 0.97 |
| kind | other-regarding reward weight: partner's wellbeing gain counts toward own reward | 0 .. 0.6 |
| sociable | affiliation reward for positive contact; loneliness cost | 0 .. 1 |
| aggressive | retaliation tendency (prior on punishing defectors), status reward | 0 .. 1 |
| brave | risk attitude: penalty on variance / injury in outcomes | 0.3 .. 1.5 |
| industrious | competence reward for work done | 0 .. 1 |
| prudent | weight on future food security (also sets bootstrapping lambda) | lambda 0.5 .. 0.9 |

- Inequity aversion (Fehr-Schmidt): reward includes -alpha*max(other_gain - own_gain, 0)
  - beta*max(own_gain - other_gain, 0), with alpha from aggressive and beta from kind. This gives
  envy and guilt as learned pressures rather than scripted moods.
- Personality is the PRIOR (initial values and parameters). Experience then moves the values, so two
  equally kind colonists diverge if one keeps getting exploited.
- Slow trait drift (optional, S6): repeated outcomes nudge traits by tiny steps (kind people who are
  repeatedly betrayed grow warier).

---------------------------------------------------------------------------------------------------
## 4. Learning-based decisions (RL, browser-sized)

### 4.1 Social decision points (repeated games)
| Decision | When it fires | Game shape | Actions |
|---|---|---|---|
| SHARE | a hungry neighbour within 2 asks, I hold food | donation game / prisoner's dilemma | give / refuse |
| HELP | a colonist within 6 is attacked | volunteer's dilemma | go help / stay |
| TEACH | idle near someone who lacks a recipe I know | public good | show / keep |
| JOIN | someone nearby is building or hunting | stag hunt | join / work alone |
| PUNISH | someone defected on me or my friend | costly punishment | confront / avoid / ignore |
| LEAVE | evening review (r81) | outside option | stay / join group / go alone |

Each replaces the matching hand-tuned formula behind its own flag.

### 4.2 State features (coarse, tabular)
trust in the partner (3 buckets), warmth (3), own need (3), partner need (2), outcome of the last
dealing with this partner (3: none / they cooperated / they defected). About 160 states per decision
type, so a per-colonist table is a few hundred numbers.

### 4.3 Algorithm
- Expected Sarsa with constant alpha (S&B ch. 6): on-policy, low variance, safe while exploring,
  and constant alpha because the other colonists are learning too (non-stationary multi-agent
  setting; S&B ch. 2).
- Delayed credit: the payoff of sharing arrives days later (reciprocity), so each decision opens an
  eligibility trace (S&B ch. 12) that decays with gamma*lambda; outcomes credit recent decisions with
  that partner. lambda from `prudent`, intermediate by design (S&B: go toward MC, never all the way).
- Model-based look-ahead (Dyna-lite, S&B ch. 8): before a social choice, the colonist runs 1-step
  planning with its partner model: Q_plan = immediate cost + gamma * P(reciprocate) * expected return.
  The decision uses the max of learned and planned values blended by experience count (little
  experience means trust the model).
- Exploration: epsilon-greedy from `curious`, using the seeded generator. Optimistic start for the
  curious, pessimistic for the prudent.

### 4.4 Rewards (what, never how; S&B ch. 3)
Per-colonist reward each day = personality-weighted sum of:
need satisfaction delta (food, water, warmth, health) + affiliation (positive contacts) + status
(being sought out, taught from) + competence (work done) + other-regarding term (kind) +
inequity term (Fehr-Schmidt) - injury and fear. No reward for any specific social action itself:
cooperation must pay off through its consequences, or it will not be learned.

### 4.5 Intentions as options (temporal abstraction, S&B ch. 17)
Long-running intentions are options with an initiation set, a rule-based policy and a termination
condition: APPRENTICE under X, COURT / bond with X, AVOID X, LEAVE the colony, FOUND a group, RETURN.
Option values are learned with SMDP Q-learning from how each option turned out (for the colonist
and, through social learning below, for those who watched). r81's evening weighing becomes the LEAVE
option's initiation and its learned value replaces the fixed threshold.

---------------------------------------------------------------------------------------------------
## 5. Social learning (cultural transmission, as in Eos but reduced)
- Payoff-biased imitation: each evening a colonist may copy part of a respected neighbour's values
  for one decision type: Q_i <- Q_i + eta * (Q_j - Q_i), where eta is set by how much better j has
  fared (seen wellbeing) and by i's trust in j. Copy only what paid off for the demonstrator
  (the Eos rule).
- Prestige and conformity: who is watched depends on visible success (health, food, being sought
  out) and on similarity; a weak conformity pull toward the camp's majority choice.
- Gossip feeds reputation (section 2), so defectors can become known by colonists they never met.

---------------------------------------------------------------------------------------------------
## 6. Evolution and offline brains
- S6: personality is inherited from both parents with small mutation (births exist). Over
  generations, which profiles do the biomes select for? (cooperation vs exploitation)
- S7: offline starting brains (Eos-style): export (state, action, reward) logs from panel runs, train
  in Python (same Expected Sarsa or fitted Q), load as JSON priors for founders. Compared against
  personality-only priors in a panel.

---------------------------------------------------------------------------------------------------
## 7. What we measure (each phase pre-registers one primary)
- Trust differentiation: spread of a colonist's trust across partners (beliefs carry information).
- Personality to behaviour: correlation of trait with choice rate (kind -> SHARE). Should be
  positive but well below 1 (experience matters).
- Learning: rate of cooperation with partners who reciprocate vs with those who do not, over time.
  The gap should open (colonists learn whom to trust).
- Reciprocity index: per pair, correlation of help given and help received.
- Exclusion: colonists with low reputation get refused more (indirect reciprocity works).
- Strategy census: classify colonists' learned policies (always-give, tit-for-tat-like, always-refuse)
  and watch the mix change across a run and across generations.
- Guards on every round: alive, techs, extinctions not significantly worse (24 worlds, paired).

---------------------------------------------------------------------------------------------------
## 8. Phases (one flag and one panel each)
| Phase | Builds | Primary |
|---|---|---|
| S1 | reputation counts, trust, partner response model, Bonds shows trust | trust differentiation > 0 (render + belief only; decisions unchanged) |
| S2 | personality -> learning parameters and reward weights (no decisions use them yet) | parameters logged; inert |
| S3 | SHARE and HELP become learned (Expected Sarsa + traces + 1-step model look-ahead) | learning gap opens (cooperation with reciprocators > with defectors) |
| S4 | TEACH, JOIN, PUNISH learned | reciprocity index rises |
| S5 | intentions as options (APPRENTICE, AVOID, LEAVE, FOUND, RETURN); r81 becomes LEAVE | option values differentiate by outcome |
| S6 | social learning (imitation) + gossip | exclusion of low-reputation colonists |
| S7 | inheritance + mutation of personality | strategy mix shifts across generations |
| S8 | offline starting brains | founders' early choices better than personality-only priors |

## 9. Later layers (queued, Dyl-ordered)
- Agent-planned building: walls raised one at a time where a colonist feels a need (wind on its bed,
  a predator's approach, an exposed store); rooms only when walls close a loop. Replaces the fixed
  per-world blueprint (which contradicts the earlier ruling that shelter must come from agents).
  The same option machinery (BUILD option) and the planner (section 4.3) carry over.
- Combinatorial making: items as compositions of functions (point, edge, mass, binding, handle) over
  material properties via the existing interaction layer; colonists invent methods, physics-like
  rules say what works, working methods spread through teaching. Replaces fixed templates.

## 10. Not doing (now)
- No shared brain (Eos: test-bed condition only); no LLM; no deep networks live in the browser.
- No learning for movement or basic needs (rules are fine there, as Dyl said).
- No deception or lying in gossip in v1 (needs beliefs about beliefs; revisit after S6).

## 11. Risks
- Too slow to learn within a lifetime: social events are sparse. Mitigations: model look-ahead,
  imitation, personality priors, offline brains (S8).
- Learning makes runs noisier; panels may need 48 worlds to see effects. Decide per phase.
- Reward mis-specification (agents optimise a proxy): rewards are outcomes only (section 4.4).

---------------------------------------------------------------------------------------------------
## 12. Decisions after review (Dyl, 2026-12-01 evening)
- Agents must be competent at tick 0: brains are TRAINED BEFORE a world starts (behaviour cloning of
  today's rules first, then RL improvement offline), then keep learning live.
- The WHY of actions should come from real signals (hunger, thirst, fatigue, cold, pain, fear,
  loneliness) feeding learned choices; rules carry out the HOW. BUT survival was only just made stable,
  so: today's eat/drink/sleep/warmth/flee rules stay as REFLEXES that always win when a need is
  critical; learning chooses only when nothing is critical; a survival choice moves to learning only
  after a panel shows it beats the rule, one need at a time.
- Training: Python learner + the headless game (Eos-style).
- Uniqueness: genome = 8 traits + ~6 seeded QUIRKS per colonist (yes); one trained base brain that
  takes the genome as input (trained over thousands of random genomes, no presets); children get a
  mixed, mutated genome and pick up habits by WATCHING PARENTS (upbringing), not by inheritance.
- Frozen base + personal layer: liked, under refinement (section 13 pending).

## 13. Survival-learning experiment A-D (Dyl 18:14: "test A through D to see if we can get around hard coding basic survival skills")
Arms on the 24 canonical worlds, base brain trained on held-out seeds:
- R  today's rules (reference)          Z  trained base only (no personal layer)
- A  frozen base + personal layer       B  each colonist fine-tunes a full copy
- C  frozen base + ~12 personal knobs   D  A with an experience-earned handover
- A+ A with FALLIBLE reflexes (a reflex fires only if the colonist notices in time)
Learned arms have no hard-coded triggers. Rules still carry out the chosen action.
Observation: hunger, thirst, fatigue, cold, pain, fear (nearest predator), distance to known food,
water and shelter, time of day, carrying food, genome (8 traits + quirks). Options: eat, drink,
sleep, warm, flee, carry on. Reward: homeostatic drive reduction (Keramati & Gutkin 2014), cost for
any need near danger, large cost for death. Training: Python learner + headless game; behaviour
cloning of today's rules first, then batch value learning (Expected-Sarsa / fitted Q) over
iterations of seeded rollouts. Staged: prove the pipeline on 4 worlds (A, D), then the full set.

## 14. Fallibility (Dyl 18:2x: agents should still make mistakes / dumb decisions)
Mistakes must have causes a viewer can trace, and must not collapse survival:
- intelligence sets decision noise (softmax temperature): duller colonists choose worse more often;
- absorption: industrious/curious colonists notice hunger and thirst late while working or exploring;
- stress and fear narrow attention (needs register late);
- habit slips: an older habit sometimes wins over a newer learned choice;
- reflexes (in A+) fire only if the colonist notices in time.
New metric for every survival round: deaths by NEGLECT (starved or died of thirst with food or water
within reach), reported beside alive and extinctions.

## 15. Provenance note
Commit 800f9aa (opt-in `sl` share-or-keep/trust/gossip) carries this session's ID but quotes Dyl
messages this conversation never received; it broke the build (SL name collision, fixed in 9cfc2e7).
No Agon: Eos content is on colony-sim; the only Eos-named commits are Dyl's own October README edits on
ecology / measurement / minimal-baseline / body-model.

## 16. Brains experiment, stage 1 results (branch `brains`)
Alive at tick 6000 on temperate21 / desert21 / tundra21 / alpine3 (rules: 23 / 24 / 11 / 8 = 66):
- linear copy of the rules (95% match on rules' own states): 9 / 9 / 2 / 0 = 20 (tau 1.0)
- small neural net + 3 DAgger rounds (93% match on its own states): 8 / 7 / 0 / 9 = 24 (tau 1.0); 10 / 15 / 4 / 5 = 34 (tau 0.5)
- same + 6-tick commitment: 9 / 9 / 2 / 10 = 30 (no gain: per-tick flicker is not the cause)
Verdict: copying the rules plateaus at about half the rules' survival; starvation dominates. Learning by copying does not get
around hard-coded survival. Next: reinforcement learning from homeostatic reward, initialised from this brain.
Speed (correction): a world takes about a minute alone; "6 minutes" was two worlds sharing 2 cores. Profiling found the
per-tick rewind snapshot (46% of advance's own time) and blocked()'s triple key build (~20%). AGON_P.headless skips the
snapshot; blocked() builds one key. Ticks ~30% faster, hashes identical (temperate21, alpine3). A Node runner was not built:
the sim cost is the same outside Chromium, and 2 cores cap parallelism.

## 17. Stage 2: reinforcement learning, and follow-through (options)
PPO run 1 (40 iterations x 4 one-year episodes, per-tick decisions, from the 34-survivor brain): no learning. Survivors on
the same training worlds were 176 in the first 18-iteration cycle and 175 in the second; the action mix did not move;
weights moved ~6%. Reference point missed before training: the rules keep 59/101 and 66/104 alive on the first two
training batches over one year, while the brain kept 7/47 and 5/47 adults.
Root cause (measured on forest5): the brain re-chose every tick and its choice overrode the rules' sticky flags, so drink
runs lasted ~2 ticks and eat runs ~7-11: trips were abandoned half-way. Per-tick exploration noise makes completing a trip
(and so ever seeing its reward) rare; the 6-tick hold was far shorter than a trip.
Fix, BN.follow (options with the rules' own termination): a started meal / drink / sleep runs to fed (pEF) / watered
(0.85) / rested (0.9), dropped early only when another need is critical (<0.15). The brain decides WHEN to start and WHICH
need first, from perceived (absorbed / frightened) needs and personality; it still starts late (median fullness 0.14 at
the start of a meal vs the rules' 0.2-0.55), which is the fallible part.
Result, no further training (4 canonical worlds, 6000 ticks):
- rules: 66 alive, 73 dead, starvation 43, thirst 2
- follow brain tau 1.0: 53 alive, 87 dead, starvation 43, thirst 26 (tau 0.5: 51)
Starvation equals the rules; the whole gap is thirst. Brain off: hashes still match.
PPO run 2: decision-level (semi-MDP) credit; only ticks where the brain chose are policy samples, each credited with the
discounted reward until the next decision, GAE over decisions; Adam step counts split per network (bug in run 1).
PPO run 2 result (30 iterations, ~55 min): training worlds revisited in iterations 18-29 kept 282 alive vs 241 in 0-11
(+17%, one-year episodes, noisy). Held-out 4 worlds, tau 1.0: 55 alive (21 / 18 / 10 / 6), 94 dead, starvation 51,
thirst 20 (follow brain before RL: 53 alive, starvation 43, thirst 26). Thirst fell, starvation rose; +2 alive is inside
single-seed noise. Verdict: follow-through closed most of the gap (34 -> 53 of 66); RL on top gave no measurable gain at
this budget. Weights: tools/brains/brain_rl_opt30.json.

## 18. All 24 held-out worlds (12 biomes x seeds 3, 21), 6000 ticks, tau 1.0
Rules rerun hash-matched the shipped reference on 24/24.
| arm | alive | dead | starvation | thirst |
|---|---|---|---|---|
| rules | 349 | 568 | 366 | 32 |
| follow brain (Z, no RL) | 259 (74%) | 595 | 305 | 153 |
| follow + PPO run 2 | 270 (77%) | 626 | 353 | 117 |
The brain starves LESS than the rules; its whole deficit is thirst. RL's +11 is inside per-world noise (single worlds
swing by 10+, e.g. wetland follow 26 vs RL 13). Follow >= rules on 6 of 24 worlds (alpine, forest, highlands).
The follow brain is the shared base (Z) for the A-D arms.

## 19. In-life personal layer (arms A and C), BN.personal
C = 7 knobs per colonist (bias per option + felt hunger / thirst / tiredness pull); A = linear correction on all 30
features. Learned during life by REINFORCE on drive REDUCTION over each finished option, own running baseline, learning
rate x intel gene. (Reward on drive level instead would teach that eating is bad: one only eats when hungry.)
Smoke, temperate21 3000 ticks, plr 0.05: no errors; 60-500 updates per colonist; C colonists raised drink bias and
thirst pull most (they learn to drink more, the base's weakness), but |w| <= 0.2. Panel: A, C at plr 0.05 and 0.25.
Panel result (24 worlds, tau 1.0; one run per world, per-world sd of the difference ~4.5, so +-2/world is the bar):
| arm | alive | vs follow, mean/world | starvation | thirst |
|---|---|---|---|---|
| C, plr 0.05 | 235 | -1.0 | 328 | 139 |
| C, plr 0.25 | 224 | -1.5 | 334 | 128 |
| A, plr 0.05 | 252 | -0.3 | 322 | 133 |
| A, plr 0.25 | 268 | +0.4 | 358 | 140 |
No arm moves survival measurably. Every brain trades a few thirst deaths for starvation; needs deaths stay ~460 for all
brains vs 398 for the rules. In-life learning gets too weak a signal: the cost of drinking late accrues over many
one-tick 'carry on' options, each only slightly worse.
Likelier root cause of the thirst gap: the base was cloned PER TICK (labels mostly "keep doing what you are doing"),
while under follow-through only START decisions matter. Next: DAgger on start decisions only (dagger_follow.py: the
brain plays with follow on; kept ticks are not logged).
DAgger on start decisions (3 iterations x 8 training worlds, follow on): held-out recall none 0.97 / eat 0.95 / drink
0.87 / sleep 0.97. 24 worlds: 251 alive, starvation 290, thirst 151 (follow base 259 / 305 / 153). No gain: imitation of
the rules' decisions is no longer the limit.
Remaining suspect: the designed fallibility. The brain acts on PERCEIVED needs (absorption up to +0.12, fear up to +0.1
on felt fullness and hydration) with intel-scaled noise; the rules see true needs, deterministically. Ablation running:
same brain with absorb = fear = 0 (tau 1.0), and also tau 0.3.
Fallibility ablation (24 worlds, start-decision brain): absorb = fear = 0, tau 1.0: 230 alive, thirst 130; same with
tau 0.3: 268 alive, thirst 136. The built-in mistakes are NOT the cause of the thirst gap.
Structural cause found (temperate21, 3000 ticks, adult-ticks): the rules want food AND water at once 12.5% of the time,
41% of all wanting-water time; the brain never does (one option at a time) and wants water 18% of the time vs 30%.
The DAgger label also hid it: label = sleep ? 3 : eat ? 1 : drink ? 2 : 0, so "both" was taught as "eat".
Fix: fifth option 'both' (eat and drink on the way, kept until fed AND watered), label 4 when the rules want both. Still
learned, no hard-coded trigger. Personal layer stays 4-option only. Training: DAgger 3 iterations from the start-decision
brain, then 24 worlds.
'Both' result: 0 'both' labels in ~40k decisions, so the brain stayed 4-output (253 alive = no change). Reason: the rules
do NOT serve food and water together. When both flags are on they commit to the LOWER need and re-check every 12 ticks
(a.nc / a.ncT), interleaving a few bites and a few sips. Follow-through instead kept a meal to fed and only broke off for
water at hydration 0.15. 'Both' removed. Fix: the rules' own switch as a follow-through stop: a meal ends after >= 12
ticks if thirst has become the lower need by 0.05 (and below pD), a drink likewise; the brain then re-decides.
Switch result (24 worlds): 261 alive, thirst 138 (start-decision brain 251 / 151). Inside noise. Rules hashes still match.
Four guessed fixes (RL, personal layer, fallibility off, food-and-water switch) each moved thirst little, so the next step
was evidence: trace the last 200 ticks of every brain colonist who died of thirst (grassland21: brain 14 thirst deaths,
rules 1). Finding: in the final ~100 ticks with hydration < 0.3, ~70 were in the SLEEP option. Follow-through woke a
sleeper only at need < 0.15; the rules wake at < 0.25 (if energy >= 0.15). Fixed to the rules' wake rule: grassland21
thirst deaths 11 -> 7.
The remaining deaths follow a chain: a long walk to food while fullness hits 0, energy collapses to ~0, sleep never
restores it, and the exhausted are exempt from waking (also true in the rules). So what is left is edge-case plumbing
between the brain's choice and the game's execution, not the decisions themselves (95% agreement with the rules).
Wake fix result (24 worlds): 231 alive, thirst 153 (switch: 261 / 138). No gain; the grassland21 drop was that world's
noise. Kept, since it is the rules' own wake rule, but it is not the answer.

## 20. Where the learned-survival experiment stands (stop point for Dyl's decision)
Five fixes after follow-through (RL, in-life personal layer, fallibility off, start-decision DAgger, lower-need switch,
wake rule) each landed inside per-world noise. Every brain sits at 231-270 alive vs the rules' 349 (66-77%), needs deaths
~440-480 vs 398. The brain agrees with the rules' decisions ~95% of the time; the loss lives in the hand-off between a
learned choice and the rules' execution machinery (one-need commitment, failing-approach monitor, wake rules, emergency
overrides), each of which has to be re-derived inside follow-through, and each recovers little alone.
Options:
1. Learned TIMING inside the rules (recommended): keep every rule mechanism; the brain (or each colonist's personal
   knobs) sets only WHEN to start: the eat / drink / sleep thresholds pE, pD, slpThr. Personality and fallibility act on
   those thresholds. PNEED (r82, opt-in, never paneled) is the hand-set version of this. Expected survival near the rules;
   personality-dependent; mistakes traceable (late thresholds, absorption, fear). Gives up "no hard-coded survival skill":
   the skill's structure stays hand-written, only its timing is learned.
2. Keep the full learned replacement and accept ~25-30% fewer survivors (could be offset elsewhere, e.g. food abundance).
3. Keep debugging the hand-off: diminishing returns; no single fix found >2 colonists/world.

## 21. Option 1: learned / personal TIMING inside the rules (iterate-refine, max 3 rounds)
Criteria (24 worlds): (1) alive >= 90% of rules (>= 314); (2) per-colonist meal-start fullness sd >= 0.05 and some trait
|r| >= 0.3; (3) needs deaths > 398 and <= 458, the extra coming from distracted / dull colonists; (4) rules-off hashes
match; (5) no errors.
Round 1 build: PNEED (prudence sets margin and meal size, r82) + PFALL (opt-in AGON_P.pfall): the START of eating or
drinking uses perceived fullness / hydration (absorption while busy, fear above stress 0.5, dullness 0.1 x (1 - intel));
stopping, waking and the emergency switch use the true body state. Arms: pneed, pneed + pfall.
Round 1 (24 worlds): pneed 334 alive (96%), needs deaths 385; pneed + pfall 337 (97%), needs deaths 461 (starvation 428,
thirst 33). Rules-off hashes match; no errors. Personality (temperate21 + desert21, 18 colonists with >= 3 starts):
meal-start fullness sd 0.043, drink-start sd 0.078; industrious r = -0.51 with meal start (absorption); prudence r = 0.07.
Scorecard: (1) pass; (2) borderline, small sample, and the intended prudence effect is invisible; (3) 461 vs cap 458 and
attribution unmeasured; (4) pass; (5) pass. The 3-death overshoot is noise-sized: not tuned for.
Round 2: widen prudence (AGON_P.prudW margin spread 0.5 -> 1.0, prudWE meal-size spread 0.1 -> 0.2; defaults = r82);
measure on 6 worlds; attribution = traits of colonists who died of hunger / thirst vs everyone else.
Round 2 (prudW 1.0, prudWE 0.2): 287 alive (82%): FAIL (1). The careless' halved margin costs too much. Personality, 6
worlds, 58 colonists: meal-start sd 0.029 (fail), drink-start sd 0.087; industrious r -0.41 (meal), prudence r +0.31
(drink). Needs deaths 435 (within cap) but NOT attributable: needs-dead vs others intel 1.022 / 1.020, slip potential
0.067 / 0.070, prudence 0.49 / 0.48.
Finding: meals start at fullness ~0.15 whatever the personality, because the planner's last-call floor (0.2) binds
almost always (drE x (k x dE + margin) is ~0.1 for near food). Personality on the margin barely touches food timing; and
starvation is environmental (food runs out), not a timing mistake, under these rules and the base rules alike.
Round 3 (last): prudence spread back to r82; AGON_P.prudFloor 0.12 raises the floor for the prudent only (0.2 .. 0.32
for food, 0.15 .. 0.27 for water); the careless keep the shared floor.
Round 3 (pneed + pfall + prudFloor 0.12): 321 alive (92%), needs deaths 412 (starvation 382, thirst 30); rules-off
hashes match; no errors. Personality, 6 worlds, 61 colonists: meal-start fullness mean 0.189 sd 0.056, drink-start sd
0.100; prudence r +0.67 (meal) / +0.30 (drink); industrious -0.35 (meal); curious -0.33 (drink); intel +0.31 (meal).
Attribution: needs-dead vs others intel 0.998 / 1.039, slip potential 0.066 / 0.072, prudence 0.48 / 0.49: the late
starters are NOT the ones who die.
Final (iterate-refine, 3 rounds, stopped on budget):
| # | criterion | round 3 |
|---|---|---|
| 1 | alive >= 90% of rules | pass, 92% (round 1: 97%; the gap is inside per-world noise) |
| 2 | timing depends on personality | pass, sd 0.056, prudence r +0.67 |
| 3 | mistakes add deaths, from the fallible | count pass (412); attribution FAIL |
| 4 | rules-off unchanged | pass |
| 5 | no errors | pass |
Open: in today's worlds hunger deaths come from food running out, not from starting late, so fallibility shows in
behaviour but not in who dies. Making "dumb" deaths traceable needs deaths that were avoidable (died with food or water
in reach: the neglect metric of section 14), which is a world-design question, not a timing one.
Settings to ship if Dyl agrees: AGON_P pneed = 1, pfall = 1, prudFloor = 0.12 (all opt-in today).
Dyl 2026-12-02: make pneed / pfall / prudFloor default only AFTER watching a full run with them and confirming results.
Watch builds (tools/brains/make_watch.py): same build, settings injected, opening on temperate21 (new survival / plain
rules). Per-world spread behind the 92%: -12 jungle3, -12 temperate21 (rules 23 alive, 3 starved; new 11 alive, 24
starved), -11 savanna3 ... +8 alpine3, +8 highlands3. Temperate21 is the most informative watch: a mild world where the
new timing collapses.

## 22. Collision: trading places (r?, default on)
Walls, boulders, loose stones, furniture, temporary rubble, water, mountain, lava, cliff and ravine block movement;
one creature per tile; diagonal steps cannot squeeze between two blocked tiles (canStep and the pathfinder both check);
cliffs are climbable by ability. Gap fixed: when a walker traded places with a standing colonist or shoved a calm animal,
the walker's stamina / injury climb check and the displaced creature's step back were never checked, so a creature could
be pushed up a slope it cannot climb. Now both moves must be legal steps (tradeOK; canStep gained a `free` flag that
skips only the occupied-tile test). Refused trades over 6000 ticks: temperate21 1, alpine3 11, highlands3 46, jungle3 11.
24 worlds: 321 alive vs 349 before (-1.2 / world, per-world sd 4.7: inside noise); needs deaths 403 vs 398; no errors.
21 of 24 worlds now play out differently, so tools/brains/ref_rules.json replaces the old /tmp reference; scripts read it.

## 23. Walk animation stopping mid-game (render), and animation coverage
Cause: the frame-rate governor (Main ~4805) raised the quality tier one step after two 3-second windows averaging over
22 ms per frame, and never lowered it. Tier 5 (.agq5 svg *) stopped every SVG animation, colonists' legs included, so
one slow stretch froze the walk cycle for the rest of the game while pawns kept sliding between tiles. Measured in a
4x game: leg animations 16 at tick 10, 0 from tick 111 to 571 with 4-16 colonists walking. (Not the sim: 99% of tile
changes happen while act === 'move', the act that drives the gait; and leg animations are not restarted per tick.)
Fixes: recovery (three windows under 60% of the budget restore one step; measured 5 -> 2 in 36 s); tier 5 keeps the
pawn walk cycle (ag-step*, ag-arm*): 12 leg animations running at tier 5 for 11 walkers, other SVG animation 136 -> 32.
Combat footwork primitive 'step' had no pose and no gait (glided); now walks. Sim hashes unchanged.
Coverage: every combat primitive has a pose (jab swing thrust slash bash shove grapple shoot throw wind feint guard
taunt dash side back, plus stun / held states). Everyday acts drawn: move (walk / run / carry), eat, drink, sleep,
strike, build and craft (work; cheer on success), gather (forage), tame (wave), hurt, stumble, dead. Fall back to the
idle stand: shelter, share (giving food), down (incapacitated), rest. All crafting verbs share the one 'work' loop.

## 24. Run audit, temperate21 with pneed + pfall + prudFloor (6000 ticks, screenshots every 150)
"Half a house appears": wall artwork is per-tile SCENERY tagged with its room's build group, and the renderer drew it
when the room OPENED (shelter learned; later rooms on carpentry + markmaking), not when each wall stood. Shelter at tick
240, first wall raised at 813: from 300 to 800 the screen showed a finished room with 0 walls built, and colonists
walked through the drawn walls. Fix: each wall piece (and each corner piece, via every wall it joins) carries wks and is
drawn only while those tiles are in WALLS. Verified: tick 300 shows no walls; tick 1100 shows exactly the 3 standing
segments plus build sites. Render only; sim hashes unchanged.
Open findings (evidence, not yet fixed):
- Floors, the rug and the bench appear when a room opens, before any wall (by design per the tileOn comment).
- Famine, year 2 winter: 18 of 24 colonists starve in ticks 3694-3917 (5 rivals too). Food store sat at 0-2 meals from
  tick 900; births grew the colony 15 -> 24 with no reserve. No brake on growth without stores; winter foraging collapse.
- Thirst with water in store: 2-4 colonists thirsty and A28 died of thirst (3724) while the store held 28-46 water.
- Downed colonists get no help: A02 downed and injured at tick ~300, died of thirst at 336; no rescue / tend behaviour.

## 25. Game menu; downed-colonist care; birth brake; house drawing (2026-12-02)
Game menu (top right, Esc): Resume, Save game, Load game, New colony, Video / Audio / Game settings (the existing
settings tabs), Exit to main menu (confirm: save and exit / exit without saving / cancel; exit leaves a fresh tick-0
world behind the menu, so it offers New colony first and no Resume). Opening pauses; Resume restores play. Esc used to
jump straight to the full-screen main menu.
"Thirst with water in store" and "downed colonists get no help" were one bug. A02 (temperate21) lay DOWNED (the log
shows act 'down' as 'sleep') from tick ~257 after a fight and died of thirst at 336, 3 tiles from water, with its skin
half full. Tending meant bandaging only. Now: a downed colonist conscious >= 0.2 sips its own skin / eats its own
berries; careNeed (downed and hyd < 0.5 or sat < 0.4) joins tendNeed; the carer fills a skin at the nearest water or
fetches stored food and brings it (log "X brings water to Y, who is downed"). AGON_P.noCare turns it off.
24 worlds: thirst deaths 28 -> 8, starvation 375 -> 352, deaths 570 -> 545, alive 321 -> 342 (+0.9 / world, sd 5.7).
tools/brains/ref_rules.json regenerated; the final build matches it.
Birth brake (AGON_P.birthBrake, off by default, no extra random draws): birth chance x min(1, 0.2 + stored meals per
colonist / 2), our colony only. Panel running.
House drawing: a room's floor and furniture are drawn once all its walls stand (they exist for the sim at room open); a
door is drawn once a wall beside it stands. The storage rug and plank floor are a standalone area, unchanged.

## 26. Why colonies feel deterministic: code audit (2026-12-02)
What decides each system's outcome, from the code:
1. Colony random stream: FIXED. this.rng = mulberry(99) in the constructor and in setWorld (Main ~4164, ~4763): every
   colony on every map drew one identical decision sequence, so the same map replayed the same colony. Fixed: real
   games draw a fresh seed (state.rseed, kept in saves); harnesses keep 99 unless AGON_P.rseed is set.
2. House design: MAP-SEED TEMPLATE. CAMP (Main ~1273) generates 1-3 rooms, widths, height, doors, beds and every
   furniture position from mulberry(SEED...) at world build. Colonists never design; they only build the queued
   tiles (campTodo, nearest tile first). Same map = same house, whatever the colony is like.
3. Object placement: MAP-SEED TEMPLATE. Hearth, table, shelves, crates, stools, barrels, bench, rug are fixed in the
   same CAMP plan; crop plots are generated with the map (makeWorld ~3648).
4. Technology: DECISION-DRIVEN by design. LORE (art.js ~1600) unlocks each tech from accumulated experience patterns
   (verb x material, or event counts such as 14 hunts) behind fixed prerequisites. Variety depends on what colonists
   do; early needs (fire, cooking, binding, shelter) likely push every colony the same way first. To measure.
5. Hunting: STATE-DRIVEN, NO PREFERENCE. A hunter takes the NEAREST eligible animal (Main ~6631). No species preference
   by personality, culture or experience.
6. Social: STATE-DRIVEN. relc ties grow from contact and events; varies with positions and history. To measure.
7. Language: ABSENT. Each colonist gets one of 4 fixed name phonologies (tongue) at birth, inherited from the mother.
   No words, no drift, no dialects.
Measured test: tools/brains/diversity.py (same map x 6 colony seeds, and 6 maps).

## 27. Famine, iterate-refine rounds 1-3 (2026-12-02)
Round 1, birth brake (opt-in): starvation 352 -> 304, deaths 545 -> 500, but alive 342 -> 298 (-1.8 / world): fewer
children, not a fed colony. Off by default.
Round 2, pack >= 5 berries when the colony is short: no measurable change in carried food or store (both near 0 all
game either way); deaths moved only because the random stream shifted. Reverted.
Diagnosis (temperate21 / forest3 traces): food is never scarce in aggregate (40-80 bushes, 110-220 food, winter
included); the store sits at 0 all game; colonists eat at the bush and carry 1-3. forest3: 17 -> 24 colonists by tick
800 (13 children); first winter 21 of 22 starve in ticks 1800-2000 beside loaded bushes.
Mechanism: kbW keeps winter foraging within 12 tiles of camp unless fullness < 0.3; one berry lifts a starving colonist
past 0.3, the far patch drops out, it walks home starving and back, and exhaustion and cold kill it.
Round 3 (AGON_P.winterStay, keep the patch while still eating): forest3 first winter 1 -> 15 survivors, forest21 4 -> 11,
tundra3 4 -> 11, alpine3 12 -> 20; but 24 worlds: alive 342 -> 320, starvation 352 -> 445, die-off sum 222 -> 255.
Opt-in only.
Die-off (most of our colonists dead in any 300 ticks, now in run_world): 15 of 24 worlds already have a die-off >= 8
under the rules. The famine is a systemic boom-bust: growth to the 24 cap (about half children) with no store, then
winter. Single-behaviour patches move deaths around without breaking the cycle.

## 28. Diversity test, measured (tools/brains/diversity.py, 6000 ticks)
Same map (temperate21) x 6 colony seeds | 6 temperate maps x one colony seed (pairwise):
- Tech opening: firecraft > cooking > binding > shelter > shaping in all 12 runs (2 swap one pair). Fixed by early needs.
- Tech after the opening: diverges (wells, bedding, markmaking, hafting, adornment, footwork ...); set overlap 0.72 | 0.57.
- House plan: identical on the same map (template); build progress differs (first-20 build order overlap 0.39) | maps 0.02.
- Friendships: strong-tie counts 15-60; shared friend pairs 0.05 | 0.02. Emergent.
- Hunts: species mixes differ (grouse / bison / beaver heavy) but only via proximity; no preference.
- Language: none (4 inherited name styles).
- Survivors: 8-23 on one map | 5-17 across maps.
Before the colony-seed fix the six same-map runs were identical. Remaining scripted systems: house and furniture plan,
tech opening, nearest-prey hunting, absent language.
Round 4 (birthSeason, opt-in): alive 342 -> 326, starvation 352 -> 345, die-off >= 8 worlds 15 -> 13 (noise).
birthSeason + birthBrake: alive 342 -> 244. Stop rule: rounds 2-4 moved no criterion. The unblock is a behaviour the
colony lacks: laying in food before winter as a colony decision; folded into the decision-driven work (section 29).

## 29. Decision-driven systems (Dyl, 2026-12-03)
Chosen: houses planned by the colony as it grows; language as words that spread socially; tech opening varying with the
environment. Order by risk: language (additive, own random stream), hunting preference, tech opening, house planning.

## 30. Language and hunting, first builds (2026-12-03)
Language: there was already a colony-wide SIGN layer (about 20 fixed glyph meanings such as hunger, the camp, "leads to",
coined in conversation). New: spoken WORDS. Colonists coin words in their own tongue (art.js coinWord) for foods eaten,
animals hunted and crafts learned; every talk passes a word, adopted more readily from a friend, until the colony shares
one (naming game); children inherit with 8% copying error (driftWord); camps borrow at 6% of contacts. Own random stream,
state in s.lang: references still MATCH. Same map, two colony seeds: 0 of 10-15 colony words shared; our camp vs its rival
neighbour: 5 of 13 / 8 of 12 shared (borrowing). Inspector: Words (gold = the colony's word).
Hunting: preference per species = personality (bold + fierce lean to big game) + kills (+0.4, others x0.95) + teaching
(learner moves 20% toward the teacher's favourite). 24 worlds: alive 316 vs 342 (-1.1 / world, sd 4.9), starvation 352 ->
377. Test bug found: the state keeps only the last 5 log lines per tick and diversity.py sampled every 25 ticks, so every
log-derived diversity number (hunts, fights) was undercounted; fixed (read every tick) and rerun queued, with an
AGON_P.nearPrey comparison and 8 biomes for the tech-opening question.
Tech opening: experiments use materials at hand (wood, stone, fibre, flame are everywhere); environment-specific paths are
gated on events (spearfishing: 3 fishing trips, tactics: 14 hunts), and bare-hand fishing succeeds ~2.5% per try (pole
16%, spear 13%), so the fishing path is locked behind itself.
Rerun with the log read every tick (6 colony seeds on temperate21, 20-64 kills per colony): hunting-mix similarity between
colonies 0.75 with nearest-first and 0.75 with preferences. Preference only breaks ties among animals already in reach, so
it rarely changes the choice; the mix is what lives near camp (bison, boar, rabbit). Made opt-in (AGON_P.huntPref).
Tech opening across 8 biomes (one colony seed): 3 distinct first-five sets of 8; fire always first; biome shows mostly in
when wells and storage come.
Founders (fixed): intelligence, genes, traits and mutations came from mulberry(500 + i*7) / mulberry(900 + i*13), and
personality and looks (so names) from the map stream: A01 was one person per slot everywhere. Now drawn from the colony's
founder seed (window.__AGON_FSEED, set before makeWorld; personality and looks re-rolled after the map's draws so the map
is unchanged). Two colony seeds on one map: different names, traits, intelligence and personality; same 46 bushes and 44
animals; references MATCH (founder seed 0).

## 31. Colony-planned house: design (Dyl chose "the colony plans as it grows")
Constraints found: CAMP is generated at engine build from the MAP seed and cached per map; the camp clearing follows THIS
plan's footprint (CAMPPTS / campDist), inside a fixed oval window (local x 7..23, y 3..15); the hearth (burning from tick
0) is part of the plan; ~250 references read plan-derived sets (WALLS, FLOORS, doors, BEDS, TABLE, BENCH, ROOMX, NROOM,
CAMPW0/F0/K, CAMPBOX, wall SCENERY and furniture OBJS).
Phase 1, replan at shelter (no walls exist yet): inputs from the colony: beds from band size; hall vs rooms from mean
sociability (pers[1]); a storage room from prudence (pers[7]); placement and details from the colony seed. ~40 candidate
plans from the existing generator, each shifted so its hearth sits on the burning fire; keep those inside the camp
window and off water / boulders / blocking terrain; pick the best match to the colony; rebuild every plan-derived
structure in place (sets cleared and refilled, wall art and furniture regenerated, clearing recomputed).
Phase 2: the next room opens when sleepers outnumber beds, not only on carpentry + markmaking.
Phase 1 built (opt-in AGON_P.colonyHouse; flag off = byte-identical, speed_check MATCH on temperate21 and alpine3):
- Trigger: the tick shelter is learned (store.shelterT set), only if no wall is built and bedding/storage/carpentry are
  not yet known (nothing of the drawn plan stands). The plan is kept in store.plan and re-applied on load.
- pickHouse(colony seed, band, bushes+plots): ~40 generator candidates; the hearth may move up to 3 tiles (nearest
  fitting offset wins, 0.25 penalty per tile), because aligning it exactly fit only 1-30 of 40 plans and jungle often
  none; with the slack every tested world fits 10-34. Footprint must be inside the levelled camp ground (inCamp), on
  soil or grass, off boulders, water, bushes, plots, rival walls and blocking things. Score: -2 x |rooms - target|
  (sociability > 0.55 -> 1 hall, < 0.45 -> 3 rooms, else 2) + greed/prudence x floor area / 6 - shortfall in beds
  + 1.5 x seeded noise.
- replanCamp(P): refills every container in place (CAMP fields, ANX, NROOM, CAMPBOX, CAMPPTS, then reanchorCamp for
  doors/sets/furniture/beds), rebuilds the camp tiles (TILES/TILES0/TILESX), and redraws the house art through
  buildCampArt (the old art section, made a function; its items carry _ca so a rebuild replaces them), then reruns the
  one-time passes the art gets at load (scenery defaults, sun shadows, light heights: missing light heights crashed
  the hearth-light draw on the first try). NROOM is exported as E.nroom() since the value can now change.
- Log line: "The colony lays out its house: 2 rooms, room for 11 to sleep".
- Found on the way, unverified: a camp move (reanchorCamp after migration) looks not to be restored on load (the load path has no anchor restore). Needs a check.
Phase 1 results (8 colonies, 3000 ticks, flag on; 6 on temperate 21 with colony seeds 11-16, plus alpine 3 and desert 21):
- Every colony lays out its own house; 0 of 15 same-map pairs identical. Rooms follow sociability blurred by the seed:
  5 x 2 rooms, 1 x one hall (seed 16). Same-map overlap: outline 89% (the house must fit the ground worldgen cleared
  for the template house), walls 51%, furniture and beds 36%, windows 12%, doors 2%.
- Fixes on the way: halls never fit (one bed row; now beds on both long walls); alpine skipped the replan (carpentry
  came before shelter; furniture now moves into the new house); a room's floor boards were drawn as soon as the room
  opened, before any wall (pre-existing, template house too; TILESX now waits for the room's walls, drawing only).
- Open: beds, crates, shelves and table still show when their tech is known even if their room has no walls; colonists
  already sleep in those beds, so hiding them is a design choice, not a drawing fix. Outline variety is capped by the
  cleared ground; more would need colonists to clear land for their house.

## 32. Crafted furniture (Dyl: "they shouldn't just appear as the tech is discovered. it needs to be crafted too")
Built (opt-in AGON_P.craftFurn): beds, crates, shelves, barrels, table, stools and bench are build jobs (keys x,y,fb|fs|fc in
store.built) worked like a wall segment, from whichever of their materials the colony has most of (bed: fibre/hide/fur;
storage: wood/fibre; carpentry: wood/stone; wood-only built nothing in 9000 ticks on a colony that never gathers wood). A
piece is drawn, blocks its tile and works (bed to sleep in; storage doubling food and water keep) only once built. Queued
once its tech is known and its room's walls stand. Flag off: speed_check MATCH.
24 worlds, alive (reference 342, starvation 352, thirst 8):
- craftFurn 299 (t -2.0, 14 worse / 7 better), starvation 376, thirst 15.
- + craftCap (storage capacity not gated) 305: storage is not the cost.
- + craftLast (furniture only after every wall and roof) 296: interleaving is not the cost.
- + craftFreeBeds (beds still appear with the tech) 326 (t -0.6): late beds are most of the cost (later rooms' beds
  waited for those rooms' walls, which open only with carpentry + markmaking).
- + craftBedAny (bedrolls need no walls, 2 ticks, no material reserve) 311 (t -1.4), starvation 386, thirst 19.
Every crafted arm raises starvation by 20-34 deaths, free beds included: building furniture costs food time on top of
the systemic famine (section 27). Stopped after 4 rounds; not made default. Decision for Dyl.
Decision (Dyl, 2026-12-03): crafted furniture is the DEFAULT ("unrealistic if it's not default"); bedrolls are crafted
through the same build job (fibre/hide/fur, no walls needed, 2 ticks, no reserve). AGON_P.nocraft restores instant
furniture; AGON_P.bedWalls the slower walled-bed rule.
Food before building, by intelligence (default): the build pick needs fed > 0.45 + 0.12 (iq - 1) and watered >
0.4 + 0.12 (iq - 1), iq = g.intel clamped 0.4..2 (at iq 1 the old rule); the weighted pick, which had no hunger check
at all, now needs fed > 0.3 + 0.12 (iq - 1). Building is considered whenever ANY queued job has its material (it used
to look only at the wall material, so a stone-walled colony with fibre never picked bedrolls). AGON_P.oldBuildGate
restores the old rule. nocraft + oldBuildGate reproduces the old reference exactly (speed_check MATCH).
Next (Dyl): colony-level food planning must be semi-emergent, arising from colonists' own choices, not a scheduler.
24 worlds, crafted-furniture default + food-before-building by intelligence: alive 342 -> 326 (t -0.7, 15 worse / 8
better), starvation 352 -> 390, thirst 8 -> 16, one extinction (forest 3, which had 1 survivor before). This is the new
reference (tools/brains/ref_rules.json; the old one kept as ref_rules_precraft.json). nocraft + oldBuildGate + noIqLearn
reproduces the old reference exactly.
Intelligence-scaled learning (Dyl: "smarter colonist should get better learning parameters too"), default, opt-out
AGON_P.noIqLearn; factor = intel clamped 0.4..2, 1 = old rate: danger/safety beliefs (harm rate capped 0.9), apprentice
gain, word strength, hunting preference. Already intel-scaled before: discovery, observation, being taught, reading,
social-behaviour Q-learning, the personal habit layer (rate and decision noise). 24-world measurement pending.
Intelligence-scaled learning, 24 worlds vs the crafted default: alive 326 -> 326 (t 0.0, 12 worse / 10 better),
starvation 390 -> 352, thirst 16 -> 21, extinctions forest 3 and alpine 21 (2-3 survivors before). Kept as a requested
behaviour, not a survival fix. ref_rules.json is now this run (the current default).

## 33. Colony food planning from beliefs (Dyl: "colony level food planning needs to be semi emergent")
Built (opt-in AGON_P.foodPlan): a hunger:winter belief per colonist (founder lore by prudence; Rescorla-Wagner on winter
hunger, intel-scaled; fades after a fed winter; spreads by talk, passes to children, becomes a custom). Each colonist's
food-security target comes from it (5 a head; autumn 5 + 12 x fear x prudence; a sharp, worried colonist from late
summer). Smoke (temperate 21): belief 0.25 -> 0.8 after the first hungry winter, custom "the band now fears hunger
(winter)", warnings spread, autumn gathering x5.
Diagnosis: food is not scarce. Bushes within 15 tiles of camp hold 51-102 in winter, 37-48 prey nearby; up to 12
colonists hungry at once, often standing on or beside known food (131 of 463 hungry samples on a loaded bush). Food
flow (window.__FF, debug only): the colony picks 17-35 a season into packs and eats it back out; 0-11 reach the store;
winter food is 60-164 bites off bushes. Colonists wait to ~0.1 fed, then walk; the throughput is about break-even, so a
store could hold about one meal a head.
24 worlds vs the default (326 alive, starvation 352):
- foodPlan (targets): 315 (t -0.5), starvation 409.
- + fpSave (worried colonists keep the pack for winter, eat at bushes, haul from 2): 276 (t -2.0). Walking costs more
  than the store gains. Now behind its own test switch AGON_P.fpSave.
- + fpSave + pneed/pfall/prudFloor (eat sooner): 272 (t -2.3), starvation 391.
Stopped after 3 rounds, none better. Stockpiling is not the lever while picking barely covers eating; the levers are
production that outpaces eating (farming never starts in temperate 21: 0 plots; hunts bring down 10-20 a season but the
meat is eaten where it falls) and how far food is from where people wait. Decision for Dyl.

## 34. Production: hunters carry kills home, focus, the midden (Dyl: "do 1 2 and 3 in that order"; focus requested mid-way)
Carcass counters (debug only, window.__FF; carcasses tagged by hunter only in debug runs because the tag changes the
state hash): a temperate 21 summer killed ~120 meat; 3 reached the store, 37 spoiled before a hauler came, 64 went to
scavengers, the rest rotted. Carcasses waited for whoever next picked hauling.
- huntHome (opt-in): the hunter eats at the kill and carries the rest home; a carcass is set down whenever its carrier
  reaches the table; a fully spoiled one is dropped. Alone, carriers were distracted: of 4869 carrying samples, 2452
  heading to eat, 1029 sleeping, 571 drinking, 167 hauling, mostly within 5 tiles of the table, meat rotting.
- focus (opt-in, Dyl): a colonist committed to a task (carrying a kill; taking a full pack in, for 40 ticks after
  noticing it) ignores needs above an urgent line set by the focus gene (0.4: 0.24, 1: 0.2, 2: 0.14). Carrying time
  4869 -> 109 samples; up to 15 meat a season reaches the store.
24 worlds vs default 326 (starvation 352): huntHome 328 (t +0.1), starvation 366; huntHome + focus 304 (t -0.9),
starvation 388, thirst 21 -> 15.
- midden (opt-in): plant food eaten at camp sometimes drops seeds 2-6 tiles from the hearth that come up as food plants
  (at most 14); passing a fresh sprout is noticed (work.sprout); 3 noticings count toward cultivation (pattern
  ['ev','sprout',3]). Why: cultivation came late or never (temperate 21: year 4 or never; then 6 of 936 adult goal
  samples farmed). 24-world result pending.
24 worlds vs default 326 (starvation 352), after fixing two crashes the runs exposed (midden door check; a pre-existing
rival-name lookup in the kill log):
- midden 341 (t +0.5, 11 better / 9 worse), starvation 406, thirst 19. Smoke (seed 12): sprouts noticed from tick 222,
  cultivation at 2864 (never before on that colony), the heap holds 11-32 food near the hearth.
- huntHome + focus + midden 309 (t -0.5, 9 better / 12 worse), starvation 371.
None of the production changes (huntHome 328, +focus 304, midden 341, all three 309) moves survival beyond run-to-run
noise (|t| < 1). They change behaviour as intended (meat reaches the store; cultivation arrives; food grows near camp),
so whether to make them default is a realism decision for Dyl, as it was for crafted furniture.
Defaults (Dyl, 2026-12-03: "add both by default. just make sure focus works correctly"): huntHome and midden are on
(noHuntHome, noMidden opt out).
Focus, as first built, was neglect rather than focus: it blocked eating from the pack (the pack-eat rule needs no goal,
and focus set one), cancelled sleep at any energy above 0.2 (tired colonists hauled through the night), and only stopped
for severe cold (temp < -0.6). Fixed: a need met without leaving the task is still met (pack food, a drink at water), a
colonist tired at night (ene < 0.45) sleeps, and cold that hurts (temp < -0.3) ends the focus.
24 worlds: old default 326 -> new default (huntHome + midden) 357 (t +1.0), starvation 352 -> 371, thirst 21 -> 13;
+ fixed focus 390 (t +0.8 vs 357; 12 better / 9 worse), starvation 338, thirst 21, no extinctions. Focus made default
(noFocus opts out). Full opt-out (nocraft, oldBuildGate, noIqLearn, noHuntHome, noMidden, noFocus) reproduces the
original reference exactly.

## 35. Save fix: a camp move survives a save
Confirmed bug: a colony that broke camp (reanchorCamp on migration) was loaded back at its original site, because the
anchor was never in the game state; a save keeps the world seed and the store, and loading rebuilds the map from the
seed. Walls built at the new site are kept by tile key, so they no longer matched the camp and were lost; the
migration cooldown (_migT) was lost too. Now the move is recorded in the state (campAt, migT; top level, outside the
hashed store, so reference runs are unchanged) and restored on load; a new world clears both. Test (temperate 21,
move forced exactly as the migration code does it, saved, loaded in a fresh page): old build back at (44,0) with 0 of
1 new walls standing; fixed build at (19,3), 1 of 1 standing, cooldown kept. speed_check MATCH.
Starvation check: it kills 63-65% of everyone who dies in every reference (before and after today's changes); 37% of
everyone who ever lived now, down from 40%. It is the main killer, not an artefact of bigger colonies.

## 36. Colony house Phase 2: crowding opens the next room (inside AGON_P.colonyHouse, opt-in)
When more people sleep than the open rooms have beds for (counting the plan's beds), and the room in hand is finished,
the next room opens; knowledge (carpentry + markmaking) still opens it too. First version did nothing: the game loop
passed applyCamp only {disc, store, tick, ruin}, so the rule counted 0 sleepers; it now passes `sleepers`.
Test (temperate 21, colonyHouse, 6000 ticks): seed 14 (2 rooms) opens room 1 at 2302, the tick room 0 was finished with
24 people, instead of 3104 when carpentry + markmaking arrived; both rooms finished. Seeds 13 and 16 drew a single
hall, which has no next room: a crowded hall would need to add a room to its plan (Phase 3, not built).
speed_check MATCH (flag off).

## 37. Colony house Phase 3: a crowded colony adds a room (inside AGON_P.colonyHouse, opt-in)
When every room is finished and more people sleep than the plan has beds for (checked every 50 ticks, at least 1500
ticks apart, at most three times), the colony extends its drawn plan: a new room on the right end of the house if the
ground allows, else the left, 3-5 tiles wide and the house's full height. The old end wall becomes the divider with a
door; beds line both long walls; windows on the new outer walls. The room is appended to the room list (room order is
build order) with a column range that leaves the shared wall to the old room; replanCamp rebuilds everything; the
Phase 2 crowding rule then opens it for building.
Ground: open ground of any kind (soil, grass, hills, sand, snow) beyond the levelled camp area, never forest, water,
mountain, cliff, ravine, ice or lava, boulders, plots, rival walls or the map edge. Bushes in the footprint are cleared
("clearing 3 bushes to make space"). First tries failed on the levelled-area rule (a hall fills almost all of it), then
on hills, then on scrap-heap bushes; each was relaxed for a reason above.
Survey (6 worlds x 4 colony seeds, plans drawn by tick 2500): an extension fits 11 of 17 (savanna and grassland nearly
always; jungle never, forest on both sides; some sites boxed in by water and a boulder). Clearing forest would open the
rest. Run (grassland 3, seed 14, a hall): extended at tick 7400 with 24 people and 10 beds; plan beds 10 -> 14; the
new room opened at once and was going up by 12000 (walls run on, divider door cut, bushes cleared). No errors; flag off
speed_check MATCH. Diagnostic: window.__GHW (test pages only) records why each attempt failed.

## 38. Culture: digging, burial, projects (opt-in AGON_P.culture; Dyl 2026-12-04)
Dyl: groups should plan together, anyone can recruit for a project (large builds, meetings, clearing the dead), with
long-horizon learning; agents should dig through emergent actions and bury the dead as a sign of culture; and the tech
system should produce discoveries with similar-but-different names and real results by emergent routes.
Built:
- DIG is a verb in the interaction layer (art.js VERBS.dig; a 'Bare ground' thing, tag ground). Colonists standing on
  open ground can try it like any experiment: bare hands work slowly (0.3), a harder or sharper tool faster
  (0.3 + 0.5 hard + 0.3 sharp). It is discovered, shown, copied, written down and read like every other combination.
  With the flag off 'earth' is never offered, so nothing changes (speed_check MATCH).
- BURIAL is a custom, not a tech. Motive per colonist per body: kin 0.6, friendship 0.25 x bond, habit 0.8 x cus, project
  member 0.6, a decayed body in camp 0.15, minus distance; acts above 0.5, only for someone who knows a dig combination
  and whose needs are met, by day. The first burier chooses a place for the dead (nearest reachable open ground 8+ tiles
  from the hearth; store.gyard); bodies are carried there and later graves go beside it on a 2-tile grid: a graveyard.
  Digging takes 12 / power ticks, shared between diggers. Burying relieves stress and grief, raises the habit (cus +0.3;
  watchers +0.1 x intelligence) and bonds the diggers. When 60% of adults hold the habit and 2+ graves exist it is logged
  as the band's way (store.rites.burial). A burial once begun is a focus task (committed 80 ticks, then free 80):
  without that, diggers were pulled off on the 8-10 tile walk and almost nothing was buried.
- PROJECTS (store.projects): with 3+ unburied dead, someone with a reason and the knowledge may call the band together.
  Members recruit whoever is near (every 5 ticks, one ask per person per 200); the answer depends on the asker's standing
  with them, sociability, the habit, and pjV, what joining has been worth before. A yes also teaches digging. A project
  ends when the dead are buried or after 800 ticks; every member's pjV moves toward the outcome (rate 0.3 x intelligence),
  their regard for the caller rises or falls, and the caller's pjLead likewise: credit assigned hundreds of ticks later.
  The structure is generic (kind, by, mem, need, done); 'bury' is the first kind.
Run (temperate 3, 10000 ticks): digging discovered at tick 60 by hand, later with bone, rock and a club; the first two
calls drew nobody; from 6885 the band buried 10 of its dead in groups of 1-3 at one ground; mean pjV 0.5 -> 0.66. On a
collapsing colony (tundra 3) calls failed and pjV fell to 0.14: starving people do not bury.
Found on the way: buried where they fell put graves inside the house (now carried out); the nearest open tile could be
unreachable (now chosen by pathfinding).
Next for projects: (1) kinds 'build' (the crowded-house extension becomes a called project, with haulers and builders),
'meet' (a gathering at the fire where beliefs and words are exchanged in bulk and proposals are put), 'clear' (a regular
round); (2) proposals put to a meeting and adopted by those present; (3) plans with steps (gather X, then build Y) whose
value is learned per step.
Tech system (design, not built): today a discovery is a (verb, tool, target) combination and a technology is a fixed
entry unlocked by a pattern over them, with a fixed English name. Proposed, in order:
 1. Names: the colony names each discovery and technology in its own words (the language system coins from the words for
    the tool and target), shown beside a plain gloss; two colonies call the same thing differently.
 2. Functions instead of entries: what a made thing does comes from its physical properties (holds liquid, keeps heat,
    cuts, bears load), so any route that reaches the property counts: a hide bag, a gourd or a fired pot all 'hold water'.
    Technologies become clusters of working recipes for a function, which allows results nobody listed.
 3. Composition: the interaction layer already evaluates nested actions (use the result of A on B). Let colonists try
    two-step compositions and keep the ones that yield something new as inventions.
 4. Findings: regularities colonists notice (meat keeps longer in cold; seeds thrown out come up; hot stones crack in
    water) recorded as named findings held in heads, taught and written; findings, not event counters, open the routes.
24 worlds, culture on vs the default: alive 390 -> 350 (t -1.0, 10 worse / 7 better), starvation 338 -> 321, thirst
21 -> 16, three extinctions (alpine 21, forest 21, tundra 21; none in the default). Within run-to-run noise on the
total, but the extinctions are a warning: stays opt-in. Not yet known whether the cost is burial time or the changed
experiment mix (digging competes with other discoveries); to check before any default.

## 39. Language 2: named discoveries, spoken signs, a translate switch (default; AGON_P.noLang2 opts out)
Dyl 2026-12-04: discoveries and technology named by the colony, similar to but not the same as ours; symbols that can
grow into real language; a translate button to see what they mean and say.
- Words for things, actions and signs: a colonist has a word for a thing or an action once they need one (langWord).
- A technique (verb, tool, target) is named by its discoverer by compounding their own words: 3 letters of the action,
  2 of the tool, the target ("dig bare hands on bare ground, and calls it 'kretun'"). Others who work it out name it
  themselves; talk settles which name the colony keeps.
- A technology takes the name of a technique that satisfies its pattern, worn down ("Qauvaur gives cooking a name:
  'rattrxa' (from 'ruttrxaikh', cook fire on berries)"). The tech panel shows the colony's word before the plain label.
- Signs get spoken words: the two who settle a sign share a word for it; words spread by the same naming game.
- Translate switch (was Signs/Words): Signs -> Their words -> Translated. Bubbles in their words read e.g.
  "no fiofriass pikeik" = closed-eye leads-to camp = "Tired, wants a bed". Log lines can carry speech with its meaning in
  double brackets, shown only when translating (first use: the ask to help bury the dead).
All of it uses the language random stream and s.lang, outside agents and store: speed_check MATCH.
Next: speech for more talk (telling where food is, warnings, teaching), word order as grammar beyond the arrow, sound
change over generations, and a lexicon panel listing the colony's words with their meanings.

## 40. Culture round 2: why colonies died out, meetings, build projects; trades (2026-12-04)
Extinction diagnosis (24 worlds, default 390 alive, none extinct): full culture 350, 3 extinct; digging discoverable
without burial 358, 2 extinct; burial with digging not an experiment 362, none extinct. The cost was digging as an
always-available experiment (open ground is nearly always underfoot, so it sat in every tinkering session and crowded out
early discoveries), not burial. Fix: the ground is offered to experiments only when there is a reason, an unburied body
within 8 tiles (AGON_P.digAny restores always). Digging is now first found after the first death.
Meetings (kind 'meet', AGON_P.noMeet off-switch): at dusk someone trusted or sociable with a matter (2+ unburied dead; a
crowded finished house) calls the band to the fire; those within 20 tiles come by regard for the caller, pjV and
sociability, and going is a focus task. For 30 ticks they stand at the fire and talk (tellKnow each tick at 0.5: words and
knowledge pass in bulk). Then each present weighs the matter by their own stake (kin among the dead or the habit; no bed
of their own) and the caller; a majority of 3+ adopts it: a bury project starts with all who agreed as members (and they
are shown digging), or the house extension goes ahead as a 'build' project whose members put building first. A failed
meeting lets someone start a burial alone and ask around, as before. With culture on, the colony-house extension happens
only through a meeting.
Trades (opt-in AGON_P.trades; Dyl: specialization from rewarded practice): every 250 ticks each adult's yield per kind of
work (kills x4, catches x2, food picked, pieces built, things made x1.5, loads x0.5, digging x0.3) is compared with the
band's average; better than the rest pulls their leaning sp[k] toward it (rate 0.3 x intelligence), unused leanings fade
(x0.85). The leaning multiplies the weight of that work in the work pick (1 + 2.5 sp) and a gravedigger's readiness to
bury. Above 0.45 for two rounds they are called by the trade (log, a thought, 'Trade' in the inspector).
Run (temperate 3, culture + trades, 10000 ticks): no digging before the first death; meetings at 5820 (too few), 6770,
7820 (agreed 2 of 3), 8670 (8 worked, all buried, rite established); trades: carrier, fisher, forager, gravedigger;
mean pjV 0.5 -> 0.61. speed_check MATCH with flags off.

## 41. Culture and trades are the default (2026-12-04; AGON_P.noCulture / noTrades opt out)
Dyl: "get culture and trades working perfectly so we can add them to the default". Criteria set first: survival within
noise and no colony extinct that survives in the default; no errors; burial, meetings and trades happen; the
meeting-decided room extension tested; opt-outs reproduce the previous reference.
24 worlds vs the previous default (390 alive, starvation 338, none extinct):
- culture alone 375 (t -0.55, 10 / 10), trades alone 388, none extinct, no errors.
- both, fed-enough 0.4 (the default): 370 (t -0.78, 6 better / 11 worse), starvation 342, none extinct, no errors.
- both, fed-enough 0.55 (cultSat): 380 (t -0.30) but forest 3 and volcanic 3 go extinct. Rejected.
Known cost, not solved in three rounds: tundra 21 (24 -> 9), temperate 21 (18 -> 7) and jungle 21 (24 -> 22 / 15) lose
in every culture run. Raising the fed-enough bar helped those and killed two others, so it is not simply time given
while hungry. Next to try: trace tundra 21 for what the survivors were doing in the die-off.
Fixes on the way: burial ground full or hemmed in (wider search, second ground); calls count only the dead of the last
2500 ticks; build projects judged by progress; burial and meeting commitments lapse when hungry.
The room extension as a meeting-decided project starts correctly (meeting, agreement, plan extended) but the room did not
get finished in tests; this only arises with the colony-drawn house (opt-in).
Reference: tools/brains/ref_rules.json is this default (370); the previous one is ref_rules_preculture.json;
noCulture + noTrades matches it exactly.

## 42. Culture round 3: digging worked out at need; two burial changes tested (2026-12-04)

Cause of the round-2 losses: dig experiments sat in the tinkering pool and crowded out other discoveries. Digging is now
out of the pool (AGON_P.digAny restores it). A colonist beside a dead relative or close friend may work out digging with
bare hands (0.04 x intelligence per check); tool variants are found while digging.
24 worlds, 6000 ticks, paired against pre-culture (390 alive):
- digging at need: 380 (t -0.35), none extinct, no errors. Tundra 21 9 -> 16, temperate 21 7 -> 13.
- jungle 21's gap (24 -> 13) is chance: over six colony seeds culture on averages 14.0 alive, off 11.5; trades alone
  reproduces the culture-off run exactly.
Two further changes, each tested alone against the 380 run:
- graves allowed on forest floor (terrain 2): 378 (t -0.23; forest 3 9 -> 2, wetland 3 1 -> 6, 22 worlds identical). Kept;
  AGON_P.cultNoForest restores the old rule.
- watchers of a burial may learn digging: 361 (t -1.94; 6 worse, 1 better). Not default; AGON_P.cultWatch turns it on.
  Mechanism not traced: more diggers means more burial labour, but the extra random draw alone also changes the run.
Default = digging at need + forest-floor graves = 378, starvation 341 of 524 deaths. This is tools/brains/ref_rules.json;
ref_rules_preculture.json still matches noCulture + noTrades exactly.
Open: neither change altered either jungle world (both runs identical), so burial there stays rare (2 buried of about 19
dead on jungle 21, colony seed 3) for a reason not yet found. Tundra 21 is 16 against 24 with culture off.

## 43. Why jungle does not bury: hunger, and children's kills rotting (2026-12-04)

Traced jungle 3 and 21. Burial is rare there because the colony is too hungry: on two worlds nobody near a dead relative
or friend was ever fed enough (sat and hyd > 0.4) to work out digging; on the third 16 died within 350 ticks and the
2-3 survivors buried one. The fed gate is doing its job; not changed.
The hunger had a cause. Jungle hunters killed 128-155 meat per 1000 ticks and almost none reached the store. A child who
makes a kill shoulders the carcass (huntHome has no age check) but focus excluded children, so they wandered off to
eat, drink and sleep until it went off. Jungle 3: 1172 of 1173 carrying ticks were children, none focused; 259 meat
went off on the way, 88 stored. (Nobody born in the colony grows up inside a 6000-tick run, so the young do much of
the big-game carrying.)
Fix (default; AGON_P.noChildCarry opts out): a child carrying a kill is covered by focus like an adult.
Jungle 3: carried kills butchered 4 of 17 -> 13 of 16; meat stored 66 -> 251.
24 worlds: 378 -> 413 alive (t +1.76; 11 better, 6 worse), starvation deaths 341 -> 322, no errors. Against pre-culture
390: t +0.70. Best total so far.
One extinction: forest 3 (2 -> 0). It was 10 before culture, 9, then 2. Forest 3 has little game (66 meat killed in the
whole run, 3 butchered) and loses 22 -> 10 in the first 2000 ticks on every build, so the fix has almost nothing to act
on there. Six colony seeds: 3.2 alive with the fix, 4.5 without (0 to 3 lower each); small, direction not explained.
Savanna 3 also fell (17 -> 9), untraced. Jungle 21 unchanged at 13.
Reference: tools/brains/ref_rules.json is this default (413). noCulture + noTrades no longer matches
ref_rules_preculture.json unless noChildCarry is also set.

## 44. Open items traced: forest 3, savanna 3, births (2026-12-04)

Savanna 3 (17 -> 9 after section 43): a fishing bug. A hungry colonist with a pole or spear went to the bank whenever the
water held any 3 fish. Once pole fishing was found the carp were fished out; the total stayed high on turtles, which a
pole cannot take, and fishers waited there starving (1279 starving ticks in 500; 24 -> 9 beside 100+ plant food).
First fix (own-method stock >= 3): savanna 3 9 -> 15 but 24 worlds 413 -> 400 (t -1.01); too strict, it stopped fishing
that still paid (grassland 21 21 -> 13). Adopted instead (default):
- fishCan: the bank counts only if the colonist's own method has 1.5+ catchable, the least fishTake yields from
  (AGON_P.oldFishGate restores the any-3-fish test);
- after 25 empty tries the fisher gives the bank up for 200 ticks (AGON_P.noFishQuit).
24 worlds: 413 -> 417 (t +0.45; 4 better, 3 worse, 17 identical), no errors, no new extinction. Savanna 3 9 -> 16.
Reference: tools/brains/ref_rules.json is this default (417).

Forest 3 (extinct): not a bug. First-winter famine: 12 -> 24 in year one (13 children), store empty, the whole map holds
70-150 edible units against about 90 eaten per 250 ticks; 15 starve within 200 ticks of winter. 40-60 prey on the map,
kills 4-7 per 1000 ticks.

Births, both opt-in settings measured on the section-43 build (413 alive, 507 deaths, 322 starved):
- birthBrake: much worse (16 worlds down, 5 up; highlands 3 24 -> 6; alpine 21 extinct).
- birthSeason: 367 alive (t -1.60), deaths 453, starved 245; jungle 21 13 -> 23, forest 3 0 -> 5; volcanic and tundra lose;
  forest 21 extinct.
Neither adopted. Alive-at-end counts heads, so fewer births scores lower even when fewer starve; a deaths-based or
per-capita measure would rank birthSeason higher. Left for Dyl to decide.
Minor, not fixed: a hauler may walk to a carcass already rotted on the ground, pick it up and drop it next tick.

## 45. Why the worst worlds do not hunt: two changes tried, neither adopted (2026-12-04)

Forest 3, forest 21, jungle 21 and wetland 3 had no armed colonist after 3000 ticks, holding 170-550 wood. Every weapon
needs shaping, and shaping needs a hard thing (stone, flint, bone); the tech tree hangs off it (10 discoveries against 42
on grassland 3). Forest 3 found "hit stick on stick" at tick 118 and it counted for nothing.
Separately, the stall escalation (hungry, 16 ticks without improvement) sets huntBan for 50 ticks whether or not the
colonist was hunting: forest 3, armed colonists with prey within 4 tiles were banned 74% of hungry ticks.
Tried, 24 worlds against the 417 reference:
- AGON_P.escHuntOnly (ban only after a hunt): 335 (t -2.30). Forest 3 0 -> 4, jungle 3 9 -> 15, savanna 3 16 -> 23, but
  volcanic 3 18 -> 0, alpine 3 24 -> 7, tundra 3 20 -> 5, volcanic 21 21 -> 8. The blanket ban protects cold and rocky
  colonies; why is not traced (guess: the starving chase prey they cannot bring down in place of foraging).
- AGON_P.woodShaping (hit wood on wood counts toward shaping): 412 (t -0.56), forest 3 still extinct. Colonists arm by
  tick 500 but meat barely rises while the ban holds.
- both: 336.
Neither is default. Default is unchanged from section 44 and matches ref_rules.json (417).
Lesson: forest 3 alone suggested both were plain bugs (15 alive after the first winter against 7-10). One world is not
evidence; run the 24 before calling it.
Jungle burial re-checked on the section-44 build: jungle 3 still none (26 unburied; 135 of 5184 chances fell while fed).
Not fixed: a carcass set down near the table almost spoiled is picked up and dropped again; a wasted walk, no food lost.

## 46. What the freed hunters do (2026-12-05)

Traced escHuntOnly against default on the two worst losers of section 45.
- Alpine 3 (24 -> 7): runs track each other to tick 5000 (24 alive in both; escHuntOnly brings in more meat), then in the
  last winter 15 die of cold with the ban lifted, none with it. Unbanned hungry colonists go after prey in deep cold.
- Volcanic 3 (18 -> 0): hungry hunting time barely differs (306 against 231 ticks). Both crash 18 -> 5 in the first
  winter; default happens to recover through births, the other does not. Bottleneck luck, not hunting.
The guess in section 45 (hopeless chases of large prey) is wrong: hunting time is under 2% of hungry time either way.
Tried escHuntOnly = 2 (the cold, temp < -0.2, keep the blanket ban). One run each: alpine 3 10 (ref 24), tundra 3 7
(ref 20), highlands 21 15 (ref 19), forest 3 6 (ref 0). No better than escHuntOnly = 1 on the cold worlds, so no 24-world
run was spent on it. Third failed variant of this rule: stopped here. Default unchanged, matches ref_rules.json (417).
What is left unexplained: why a rule that changes under 2% of hungry time moves cold worlds so much. Most likely these
worlds pass through 5-10 person bottlenecks where any change of trajectory decides recovery; if so the 24-world score is
measuring luck at the bottleneck, and more colony seeds per world would be needed to see a real effect of this size.

## 47. Multi-seed test; survivors and deaths side by side (2026-12-05)

tools/brains/multiseed.py: 10 harsh worlds x colony seeds 99, 7, 23 (30 runs per arm), or MS_SET=mild for the other 14
reference worlds x seeds 99, 7 (28 runs). run_world.py now also returns our own deaths by cause, births, the smallest the
colony got and person-ticks. multiseed_report.py pairs an arm against a base on every measure.

Harsh worlds (default: alive 216, deaths 678, starved 463, froze 158, born 534, extinct 4):
  birthSeason      alive 277 (t +2.28)  deaths 553 (t -3.52)  starved 377  froze 125  born 470  extinct 3
  woodShaping      alive 201 (t -0.52)  deaths 715 (t +1.21)  starved 480  froze 177  born 556  extinct 4
  escHuntOnly      alive 307 (t +2.42)  deaths 615 (t -1.58)  starved 433  froze 124  born 562  extinct 3
  season + esc     alive 226 (t +0.41)  deaths 583 (t -3.61)  starved 365  froze 177  born 449  extinct 4
Mild worlds (default: alive 594, deaths 291, starved 198, froze 32, born 549, extinct 0):
  birthSeason      alive 530 (t -2.80)  deaths 267 (t -0.82)  starved 169  froze 11   born 461  extinct 0

Reading:
- Alive-at-end is not trustworthy even at 30 runs. escHuntOnly was -82 on the single-seed 24 worlds (t -2.30) and +91
  here (t +2.42), with the same cold worlds the big losers there and the big winners here; and two changes worth +61 and
  +91 alone give +10 together. Colony outcomes are all-or-nothing, so t overstates certainty. Single-seed verdicts on
  harsh worlds in earlier sections (including the alpine 3 cold trace in 46) should be read with that in mind.
- birthSeason lowers deaths consistently (harsh -125 and, with esc, -95; mild -24). Over all 24 worlds: alive 810 -> 807,
  deaths 969 -> 820, births 1083 -> 931. But deaths per birth barely move (0.89 -> 0.88; harsh 1.27 -> 1.18, mild
  0.53 -> 0.58): it mostly lowers turnover, fewer born and fewer dying, and does not make a given colonist much safer.
  On mild worlds colonies end smaller (21 of 28 runs have less person-time).
- escHuntOnly and woodShaping: no effect that holds up.
Nothing made default. birthSeason is a design choice for Dyl: fewer deaths and less churn for slower growth.

## 48. A middle option for births: fertility from nourishment (2026-12-05)

AGON_P.birthNour = threshold (opt-in). Each of our adults keeps a running average of sat (updated every 20 ticks, rate 0.1,
about 200 ticks of memory); a woman below the threshold does not conceive. No calendar, no colony-wide count. Tested with
multiseed.py against the section-47 default; "hunt" = escHuntOnly + woodShaping, as Dyl asked.

Harsh worlds, 30 runs (default: alive 216, deaths 678, starved 463, born 534, extinct 4):
  birthSeason          alive 277  deaths 553 (t -3.52)  starved 377  born 470  extinct 3
  birthNour 0.5        alive 281  deaths 558 (t -2.34)  starved 415  born 479  extinct 2   (20 runs up, 7 down)
  birthNour 0.5 + hunt alive 266  deaths 597 (t -1.96)  starved 409  born 503  extinct 2
  birthNour 0.4        alive 247  deaths 630 (t -1.33)  starved 427  born 517  extinct 3
Mild worlds, 28 runs (default: alive 594, deaths 291, starved 198, born 549, extinct 0):
  birthSeason          alive 530 (t -2.80)  deaths 267  starved 169  born 461
  birthNour 0.5 + hunt alive 519 (t -2.54)  deaths 284  starved 183  born 467
  birthNour 0.4        alive 568 (t -0.94)  deaths 310  starved 237 (t +1.79)  born 542  extinct 1
All 24 worlds: default alive 810 deaths 969 born 1083; birthSeason 807 / 820 / 931; birthNour 0.5 + hunt 785 / 881 / 970;
birthNour 0.4 815 / 940 / 1059.

Reading:
- The deaths saved track the births prevented, in every arm. 0.5 cuts births about as much as the calendar rule and saves
  about as many deaths; 0.4 cuts few births and saves few deaths (not distinguishable from no effect). There is no bar
  that keeps mild-world growth and the harsh-world saving: the "mild" worlds are hungry too (typical adult about half
  fed), so a bar that bites on harsh worlds bites on them.
- 0.5 alone is the most consistent arm on harsh worlds and takes forest 3 from 16 to 41 over three seeds; jungle 21 drops
  (56 -> 34) under it.
- The two hunting changes add nothing measurable on harsh worlds (alive t -0.33, deaths t +1.01 against 0.5 alone). Not
  tested alone on mild worlds.
Nothing made default. Dyl's choice: growth (default), fewer famine deaths (0.5 or birthSeason), or a weak middle (0.4).

## 49. Nourishment births made default; hunting changes left off (2026-12-05)

Dyl chose option 2: birthNour 0.5 is default (AGON_P.noBirthNour off; AGON_P.birthNour = another bar). noBirthNour
reproduces the previous reference exactly (kept as ref_rules_prenour.json); ref_rules.json regenerated on the new default.

birthNour 0.5 alone, multi-seed, against the old default:
  harsh, 30 runs   alive 216 -> 281   deaths 678 -> 558 (t -2.34)   born 534 -> 479   extinct 4 -> 2
  mild, 28 runs    alive 594 -> 562 (t -1.46)   deaths 291 -> 265   born 549 -> 491 (t -2.21)   extinct 0 -> 0
  all 58 runs      alive 810 -> 843   deaths 969 -> 823   born 1083 -> 970
So alone it costs mild worlds less than section 48's figure (519), which had the hunting changes on as well.

Against that, the single-seed 24-world reference set says the opposite: alive 417 -> 331, deaths 509 -> 535, extinct
forest 3 -> alpine 21 (highlands 3 24 -> 8, alpine 3 24 -> 14, tundra 21 15 -> 5). 58 runs over several colony seeds
outweigh 24 runs on one seed, and that set has reversed sign before (section 47), but the gap is noted, not explained.

Hunting changes (escHuntOnly + woodShaping) on top of birthNour 0.5:
  harsh  alive 281 -> 266 (t -0.33)   deaths 558 -> 597 (t +1.01)
  mild   alive 562 -> 519 (t -1.39)   deaths 265 -> 284 (t +0.50)
  all    alive 843 -> 785             deaths 823 -> 881
Not significant on either set, but every measure leans the wrong way on both. Left off; Dyl to decide.

## 50. Hunting enabled by default; three fixes tried; what the cold deaths are (2026-12-05)

Dyl: keep hunting enabled and make sure it is done correctly. Default now: hunting ban only after a failed hunt
(AGON_P.oldEscBan restores the blanket ban), wood-on-wood shaping (AGON_P.hardShaping restores stone-only), and nobody
sets out after prey while cold, temp < -0.2 (AGON_P.huntCold removes). ref_rules_prehunt.json is the reference before
this; oldEscBan + hardShaping reproduces it exactly.

Against birthNour alone (843 alive, 823 deaths, 129 froze, 592 starved over 58 colonies):
  ban lifted + wood, no rule      785 alive  881 deaths  183 froze  592 starved   (extra deaths all cold, mostly children)
  + cold rule (the default)       802 alive  880 deaths  158 froze  626 starved   (t -0.89 / +1.26)
  + plant-first (AGON_P.huntNear) harsh only: 225 alive, 618 deaths, 162 froze (cold rule alone: 267, 574, 133)
  + plant-first, hardShaping      harsh only: 244 alive, 596 deaths, 173 froze (15 colonies more cold deaths, 4 fewer)
Two separate measurements of hunting agree on size and direction (about 40-58 fewer alive, 57 more deaths per 58
colonies), so the cost is probably real, about 6% more deaths, though no single comparison is significant.

What was learned:
- Mild worlds (volcanic 21, savanna 21, highlands 21; 6 colonies): wood is inert there, the lifted ban alone costs
  115 -> 79 alive. Freed hunters with weapons chase 1-meat animals in their last ticks while plants give about 200 units
  a season. Plant-first recovers it there (107) and fails on harsh worlds, so it is opt-in.
- Harsh worlds: the extra deaths are cold, on alpine and tundra, where wood is inert. hardShaping makes no difference.
  The guess that wood was diverted from fires is wrong.
- Profile of every cold death, tundra 21 and alpine 3, three seeds, ban lifted against ban in place: 57 and 52 deaths;
  kids 59% and 57%; without clothing 91% and 100%; asleep 43 and 26; more than 6 tiles from the hearth 43% and 40%;
  mean sat 0.19 and 0.22; all in winter; none had chased prey in the last 100 ticks. The same death in both arms.
  Lifting the ban does not create a new way to die; it shifts how many die the usual way.
- So the lever on cold deaths is not hunting. It is clothing and where people sleep in winter: nearly everyone who
  freezes is unclothed and hungry, most are asleep, and four in ten are away from the fire.
Three fixes on one feature without reaching neutral: stopped. Recommendation to Dyl: the ban lift is the costly half.

## 51. Hunger: the food account, two fixes, and where adult time goes (2026-12-06)

Decisions first: the hunting-ban lift is opt-in again (AGON_P.escHuntOnly), wood shaping stays default (Dyl).

Food account, six worlds, season by season (scratch probe, not in repo): colonies are short of access, not supply.
- Burn: 0.0048 sat per tick, a berry gives 0.35, so 24 people eat about 165 portions per 500-tick season.
- Autumn: the land could grow 3-4x that (grassland 3: potential 676-1415, grown 186-265; the rest is lost on plants
  already at their cap of 3). Winter: potential 89-151 against a need of 112-165.
- The store was at or near 0 at the end of nearly every season on every world. 40-80% hungry every winter.
- Adults spend about 1% of their time picking food.

Two defects fixed (default; switches reproduce the previous reference exactly):
- haul (AGON_P.oldHaul): any carcass anywhere, rotten or unreachable, sent a hauler after it; a colonist with a full pack
  stood idle beside the table (443 of 966 hauling ticks idle on grassland 3). Now food is put down first and only a
  carcass with sp and rt below 1 counts. This also ends the wasted trips to rotten carcasses noted in section 44.
- providers (AGON_P.oldProv): pulled out of sleep mode at energy above 0.2, they shuttled bed-bush-bed for 70 ticks at a
  time. Now a latch: work until 0.35, rest until 0.75.
Harsh worlds, 30 paired colonies, against both switches off (alive 251, deaths 573, starved 422, froze 107, born 464,
extinct 4):
  two fixes             alive 257  deaths 620  starved 401  froze 166 (t +1.88)  born 517  extinct 1  person-time +6.5%
  + clothing switches   alive 262  deaths 612  starved 448  froze 131            born 514  extinct 3
  (clothing switches: clothWear 0.0015, ccSat 0.15, ccKid, ccFirst; all still off by default)
Deaths per birth 1.23, 1.20, 1.19: better feeding gives more births and winter takes the same share. Mild worlds not run.
Quick gauge, four colonies: stored per autumn 2 -> 18 with the fixes; packCap 12, foodPlan and provFrac 0.6 add nothing
(19, 14, 20); store entering winter 1 -> 4-10 against about 150 needed. No setting builds a winter store.

Cold deaths, tundra 21: 47 wraps made, 45 worn out (a wrap lasts 400-700 ticks, a year is 2000); 9 of 9 children clothed
in the first summer, none by winter. Adults unclothed 92-100% of year one: the bench rule needs sat > 0.4.

Census of adult time, four worlds, fixes in (185,541 adult ticks):
  in sleep mode, not asleep 41.4% (walking 31.3%) | asleep 28.1% | hungry goal 28.2% | exhausted (ene < 0.1) and awake
  12.5% | idle 10.2% | thirst goal 8.6% | gather goal 8.7%, picking 0.8% | asleep by day 10.4%, awake at night 32.2%
  Of the 41.4%: goal slpM and walking 14.0%; exhausted, goal needE, walking 6.9%; provider 6.2%; rested (> 0.4) 15.5%.
Tried slpThr 1.1 and 1.3 (existing tunable): no change (38.7% in sleep mode not asleep; storage the same). Entering sleep
mode is not the problem; not sleeping once in it is. sleepy is false whenever a goal is set, or sat < 0.3, or thirsty.
Going-to-bed walks, grassland 3: 795 episodes in 4000 ticks, median 2 ticks, 10% over 8; 46% of that time by colonists
with no bed. One trace: a colonist sleeps 7 ticks, walks 7 tiles to shelter, shelters one tick, walks back, sleeps 11,
walks off again, all in sleep mode. Suspected, not confirmed: beds stand outside shelter (bedrolls need no walls since
section 33), so every turn in the weather sends the sleeper to shelter and back.
Next: confirm the bed-shelter round trip, then the exhausted-and-hungry walkers; gauge each with the food account
before any multi-seed run.

## 52. Focus on gathering: instrument, switches, and the Malthusian wall (2026-12-06)

Sleep fixes tried and dropped: slpThr 1.1/1.3 (no change); staySleep (once asleep stay put; opt-in, no gain). Sleep itself
is as designed: energy drains 0.015 a tick, sleep gives 0.06, so about a quarter of the day asleep (measured 28%). "In
sleep mode, not asleep" (41%) mostly means awake under 0.62 energy; it was a misleading measure.

What the plants show: late in the first autumn on grassland 3, all 31 food plants within 15 tiles of the fire stood full
(3 of 3) and known to every adult; the store was empty. Not distance, not knowledge, not labour supply: nobody goes.

Focus instrument (scratch probe fx.py): for every stretch an adult holds a work goal, was anything done, how long, what
took over. Baseline, three colonies: gather 8.6% of adult time, 37% of stretches productive, median 6 ticks, lost to sleep
mode 40% and thirst 21%; craft 58%; water 56%; haul 41%; farm 18%; build 49%; bury and meet 100% (the two tasks focus
already covers). Goal changes 2.8 per 100 adult ticks; a need critical 13.4% of the time.

Switches (all off by default; default still matches ref_rules.json):
- focGather: a gathering trip is a commitment for up to 60 ticks; a committed gatherer picks every tick on a plant (the
  60% coin lost four ticks in ten and a lost tick fell through to wandering off the plant).
- focHold: only exhaustion (energy < 0.25), cold (temp < focCold, -0.3) or a critical need breaks a gathering or
  food-hauling commitment; a rested, fed adult starts one by day. focCold -0.5 was tried: a tundra colony fell 13 -> 2.
- packCap: portions carried (6).
Four-colony gauge (stored per autumn / store entering winter / hungry in winter):
  default 18 / 4 / 50%   focGather 34 / 14 / 49%   + focHold 40-44 / 17-24 / 43-49%   + packCap 12 48-54 / 38-42 / 35-37%
Instrument with all three: gather 21% of adult time, need critical 10.5%, stored over the run 441 -> 1248; but stretches
are still short (median 2-3 ticks, 83% of unfinished ones lost to sleep mode) and goal changes rose to 4.4. It wins by
volume of attempts, not by finishing trips. Why a held commitment still breaks every few ticks is not yet traced.
Crafting stretches that got something done fell 58% -> 22%, a third of them lost to gathering.

Harsh worlds, 30 paired colonies, against the default (alive 257, deaths 620, starved 401, froze 166, born 517, extinct 1):
  focGather + focHold + packCap 12   alive 294  deaths 660  starved 479 (t +2.17)  froze 133  born 594 (t +2.85)  extinct 3
  the same + birthSeason             alive 220  deaths 623  starved 416  froze 162  born 483  extinct 5 (t +2.11)
Deaths per birth 1.20 -> 1.11 with focus: each person is safer, the colony is larger, and more starve in absolute terms.
Fourth time the same wall: hauling fix, clothing, nourishment births, focus. Whatever eases the good seasons raises
births (birthNour reads the mother's recent meals, not the coming winter) and winter takes about the same share. The
store entering winter sets the survivors, and 38 against about 150 needed is still far short. birthSeason on top of
birthNour restricts births twice and costs colonies.
Not default. Open: why commitments break; raising the winter store 4x; a birth rule that looks ahead to winter.

## 53. Task focus: one decision for needs and work (2026-12-06)

Dyl: a systematic decision and task-focus system in which colonists decide how long to stay on a task, whether to switch,
or to do two things at once; finish focus properly and make it default.

Why the gathering commitment of section 52 still broke every few ticks (grassland 3, 1487 breaks of 9675 held ticks):
exhausted (energy < 0.25) 44%, cold 26%, thirst 8.5%, commitment ran out 5%. The breaks are real needs, but each need
starts and stops on one bar: a tick of sleep lifts energy over 0.25, the commitment resumes, four ticks later it is under
again. The same fault as the provider shuttle and the bed-to-bed moves. Every activity needs different conditions for
starting and for stopping.

Design (AGON_P.tf, off until tested):
- A colonist is always on one task: sleep, eat, drink or work. a.tk = { m, t0 }.
- Urgency of each need runs 0 (content) to 1 (critical): sleep (0.8 - ene) / 0.55, plus 0.25 at night; eat and drink
  (0.75 - x) / 0.55. Critical is 1, shifted 0.1 per point of the focus trait.
- A need-task once begun runs to done (energy 0.8, sat 0.7, hyd 0.8; eating and drinking give up after 60 ticks). Only
  another need at critical breaks it.
- Work is worth 0.45, plus 0.1 while the store is short and 0.1 in autumn. A need takes over from work when its urgency
  exceeds that by the colonist's margin a.tfM.
- The margin is learned: it starts at 0.2 x focus trait; driven to a critical need while working, it drops 0.03 x iq
  (stop sooner next time); a stint over 20 ticks that ends on an ordinary need raises it 0.01 x iq (hold longer). Bounds
  0.05 to 0.5. So how long to stay on a task is each colonist's own decision, from their own history.
- Alongside: a drink is taken when standing at water under 0.7; food in the pack is already eaten on the move.
- In work mode the old need flags are cleared and the existing choosers pick the job; a food-gathering or food-hauling
  commitment is the default job while the store is short. Providers are not pulled out of a need-task.
- Left to the existing rules: cold that hurts (temp < -0.3), orders, carrying a kill, burial, meetings; children; rivals.
Tests, as in section 52: stretches that get something done, goal changes per 100 ticks, time with a need critical, store
entering winter; then the 58-colony run.
Not yet in: learned worth of each kind of work (uses the flat 0.45), chaining errands along one route, the same decision
for children.

## 54. Task focus becomes the default (Dyl's decision, 2026-12-06)

Task focus (section 53) is now on unless `AGON_P.noTf` is set. With `noTf` the game reproduces the previous reference exactly
(`tools/brains/ref_rules_pretf.json`, checked on two worlds).

What changed between section 53 and the default:

- **Two critical needs no longer trade places.** A need-task in hand is only dropped for another critical need that is 0.25 worse.
  Eating stints went from 2-3 ticks to 15-19.
- **A daytime rest is taken where the colonist stands** (`a.napT`; `tfNoNap` restores the walk to bed). Sleeping in place on mild
  nights (`tfNightNap`) showed no gain and stays a test switch.
- **A committed gatherer picks every tick.** Task focus had still been on the old 60% coin.
- **Hunger and thirst outrank tiredness when dangerous** (`tfNoLethal` restores). Below 0.3 they weigh 1.4x; below 0.15 the sleep
  task is not taken or kept unless the colonist is too spent to walk. Before this, an exhausted and starving colonist was put on the
  sleep task, the sleep rule refused to sleep on an empty stomach, the task had switched eating off, and they stood idle at zero
  food until they died (forest 21: five adults in the first summer).

Evidence, all on development worlds (the worlds task focus was tuned on):

| | Default before | Task focus |
|---|---|---|
| Quick food test, 4 colonies: stored per autumn | 18 | 48 |
| Store entering winter | 4 | 28 |
| 30 harsh colonies: alive | 257 | 295 |
| deaths | 620 | 626 |
| starved | 401 | 423 |
| froze | 166 | 163 |
| born | 517 | 561 |
| wiped out | 1 | 2 |
| person-time lived (thousands of ticks) | 2457 | 2650 (up in 20 colonies, down in 10) |

None of the 30-colony differences is clear on its own. Read plainly: no measured harm, more food put by, more time lived, deaths
unchanged. More food still turns into more births and winter takes the same number (section 52).

Not done:

- **No held-out test.** Every world above was used while tuning. A held-out set (map seeds and random seeds never used) is still
  to be run, on a machine with more cores; it is a check on this decision, not a gate.
- The mild worlds have not been run with task focus.
- Alpine 3 (32 -> 20) and wetland 3 (19 -> 13) got worse and have not been traced.
- Not built: a learned worth per kind of work (work is a flat 0.45), chaining errands beyond drinking at water, children under
  the same decision.
