# Learning optimization plan

Date: 2026-10-31. Follows `design-audit-learning.md` (2026-10-23). Evidence: the dangerous-predators run
(code f5550cf9ebbd, 1 world, about 20M counted steps), the 100M baseline's decision check, and
`scripts/probe_learning.py`, `probe_live.py`, `predator_encounter.py`. Nothing here has been tested as a fix yet.

## Why progress has felt stalled

- The 2026-10-23 audit already found that agents do not act on their needs (17 of 17 sampled drinks at full
  water) and said to run the shared-trunk comparison first. It has not been run. The last week re-measured the
  same problem in more detail, and added world features (dangerous predators) before the learner could use them.
- A full run takes about 44 hours on the RTX 5070, or 4.7 hours on an A100 that is not reliably available.
- There is one training seed per design, so no difference between designs is established.
- There is no single scorecard, and survival can be earned by a fixed routine, so survival alone cannot show
  whether agents make decisions.

## Every learning feature, and what is known

"Tested" means a comparison of trained runs. "Measured" means read from one trained run without comparing.

| Area | Feature | Setting | Status | What is known |
|---|---|---|---|---|
| Data | Slots | 64, 8 founders | Measured | 0 conceptions blocked, 4 births in 20M steps: most slots stay empty but still cost compute |
| Data | Counted steps | All slots, dead included | Measured | About 1/8 are lived: 100M is about 1.5M lived steps per founder brain (audit) |
| Data | Parallel worlds | 1 local, 4 on A100 | Partly | 1 vs 4 not compared on one design |
| Data | One brain per agent | On | Untested | Action gradients from separate stretches do not agree (cosine -0.003) |
| Data | Shared trunk | Off | **Untested** | Built; first on the audit's list |
| Network | Conv encoder | 3 layers | Measured | 32-47% of encoder units never fire, by layer (2-5% untrained) |
| Network | Body inputs | 924, of which 49 own body, 402 speech | Measured | Own body squeezed into 64 units alongside speech, map and marks |
| Network | GRU only into policy | No skip | Untested | Fixed part of action preference is 10x the part that varies |
| Network | Size, activation | 128, ReLU, no normalisation | Untested | Policy layer: 49% never fire, 29% always |
| Network | World model, imagination | On | **Untested** | Trust stays at 0, so it does nothing to choices but still costs compute |
| Loss | Action | PPO | Measured | No measurable advantage for flee or for drinking when thirsty |
| Loss | Value | 0.5 | Measured | Explains 0.6% of return variation across lives; 57% in one short test |
| Loss | Speech | On, trains shared layers | **Untested** | 69% of encoder gradient energy; action 6% |
| Loss | Entropy | 0.005 | Tested | Floor ruled out: entropy was never the problem |
| Loss | Imitation | 0.5, memory reset | **Untested** | Small (0.10 vs 0.44 at the policy) |
| Loss | Retention | 0.1 | Tested, 1 seed | Without it: needs used better, survival up, births down (33 vs 151) |
| Sleep | Consolidation, surprise replay | On | **Untested** | 99% of settled experience is learned, so it may be delaying rather than selecting |
| Optimiser | Learning rate | 3e-4 x gene | Untested | Policy moves very little per update (KL about 3e-5) |
| Optimiser | Clip | 0.5 per agent, all outputs | Measured | Every window clipped (mean 1.74), mostly from speech and value |
| Optimiser | Epochs, minibatches | 4, min(4, worlds) | Untested | 1 world gets a quarter of the gradient steps per update of 4 worlds |
| Horizon | Gamma, lambda | 0.997, 0.95 | Untested | Lambda sees about 20 ticks |
| Reward | Alive, death, well-being | Survival | Measured | Fleeing pays when sustained (0.4-0.55 per encounter), so incentive exists |
| Reward | Relatives' deaths | On | Untested | May explain poor value estimates; not separated yet |
| Actions | Skills | One tick each | Measured | One flee earns nothing measurable, sustained flee does: suggests commitment |
| Senses | Predator state | Hunting and resting look alike | Measured | About 83% of nearby predator time is harmless |

## Method

Change one thing at a time only after screening. Every run gets the same scorecard, at least 2 seeds, and a
written pass or fail decided before it runs.

**Scorecard** (logged during training, not only after):

| Question | Measure | Proposed pass |
|---|---|---|
| Does it respond to needs? | Drink or seek water, thirsty vs full; same for food | At least 2x |
| Does it respond to danger? | Flee or fight next to a hunting predator vs far away | At least 3x |
| Is the signal learnable? | Action gradient agreement across windows | Above 0.05 |
| Can it predict? | Value explained variance | Above 0.3 |
| Can it still adapt? | Units that switch on and off, policy layer | Above 50% |
| Does it live? | Survival, deaths by cause, continuous world length | Better than baseline |

The thresholds are starting points, to be adjusted once the sanity arena shows what a working brain reaches.

## Stages

**Stage 0: a faster loop.** Cut slots from 64 to 16 for training while the cap stops nothing; check
`conceptions_blocked_by_slot_cap` stays 0. Count lived steps as the budget. Add the scorecard to the training log.

**Stage 1: can this learner learn at all?** A small arena, minutes per run: one need and one predator, same
network. Start with plain PPO, then add one feature at a time (speech, individual brains, retention, imitation,
sleep, world model). This separates a broken learner from a hard world, cheaply. If plain PPO fails here, the
fault is in the code or the observations, and no tuning of the full world can help.

**Stage 2: screen every switch together.** In the real world, a fractional factorial: 8 designs over 7 on/off
features (speech training shared layers, shared trunk, retention, imitation, sleep learning, world model,
relatives in the reward), 2 seeds each, 16 runs of about 5M lived steps. This estimates each feature's main effect
from far fewer runs than one comparison at a time. Interactions are confounded, so winners are confirmed in Stage 4.

**Stage 3: tune only what survives.** Learning rate, epochs, batch size, entropy, lambda, and new structure only
where the scorecard still fails: normalisation for inactive units, skip connection, flee commitment, value target
scaling, predator posture as an input.

**Stage 4: confirm.** Best design against baseline, 3 seeds, 100M steps on the A100, then the continuous world.

**Stage 5: back to the world.** Dangerous predators, wound infection and visible sickness, one at a time, each
judged by whether agents respond to it. Not before Stage 4 passes.

## Stage 1 results so far (2026-10-31, one seed each, about 3.4M lived steps)

Arena (`scripts/arena.py`, 12 x 12, 4 agents, 4 predators, 16 worlds; about 14-20 minutes a run). Scripted
baselines, ticks per death: random 290, fixed routine 891, a rule that reacts 8,369.

| Variant | Ticks per death, mean of last 4 scores | Bites per 1,000 |
|---|---|---|
| Plain PPO | 3,149 | 1.85 |
| + speech | 3,405 | 1.75 |
| + speech, stopgrad | 3,318 | 2.04 |
| + imitation | 3,045 | 1.41 |
| + sleep learning | 2,506 | 2.29 |
| + sleep and retention | 2,635 | 3.27 |
| + world model | 3,676 | 1.32 |
| + shared trunk | 6,759 | 1.03 |
| + lr gene | 2,649 | 2.67 |
| All as trained | 4,355 | 1.95 |

- The learner works: every variant beats the fixed routine.
- Shared trunk stands out, and it is what the 2026-10-23 audit asked to test. One seed; the same plain run repeated
  gave 3,467 and 1,252 at update 200, so this needs more seeds.
- Speech training the shared layers made no visible difference here, despite its share of the gradient.
- They survive by staying together (company 0.64-0.89 of ticks), which deters most predators. They almost never
  flee (under 2% near a hunting predator). Responses to thirst and hunger still do not pass the scorecard
  (lift under 1), though thirsty ticks are few, so that measure is weak.
- Experience: at about 275k lived steps per brain, plain PPO reached 1,252 ticks per death even here. The full-world
  run at 20M counted steps has about 300k per founder brain, in a far harder world.

## Why needs are not learned (2026-11-01)

Held need test on the full-world brains (`scripts/need_test.py`): hydration held at 0.95 or 0.1 for two days,
seek water 20.1% vs 20.0%, drink 9.9% vs 10.0%. Natural thirst cannot teach it: plain PPO in the arena had 0 thirsty
ticks of 41,194 awake.

Behaviour cloning (`scripts/bc_test.py`): the same network and inputs, copying the scripted rule, in 23 minutes.
Water acts 85% at hydration 0.1 and 0.01% at 0.95; food acts 91% and 0.02%; 7,182 ticks per death (the rule: 8,369).
So the network and inputs can represent this, and the fault is in what reinforcement learning gets to learn from.

Reinforcement learning with low needs lived and a cost for acting on a full need (`hprc/arena_needs.sh`, plain PPO,
2 seeds, about 4M lived steps; `overfull_cost` 0.05, `need_shock` 0.02). Times more water acts at hydration 0.1 than
0.95, last score per seed:

| Setup | Water, held | Food, held | Ticks per death, last score |
|---|---|---|---|
| Control | 1.06, 1.08 | 0.99, 1.01 | 2,911, 4,842 |
| Need shocks | 1.20, 1.30 | 1.19, 1.30 | 1,115, 948 |
| Cost | 1.81, 1.82 | 0.76, 1.02 | 3,485, 3,412 |
| Both | 4.68, 5.57 | 1.29, 1.21 | 1,457, 1,003 |

Shocks make the world harder, so compare both with shocks (rule 5,130, routine 659), and cost with control. The two
together work where neither does alone. Water passes the 2x mark, food does not. Food takes several acts (walk, select,
grasp, eat) before any reward, which may be why, but that is untested.

Repeat seeds, ticks per death, mean of the last 4 scores: plain 2,633, 2,501, 3,121; shared trunk 5,046, 7,932, 4,836.
The ranges do not overlap, and seed 0 agrees (3,149 and 6,759). Shared trunk is about twice as good here.

Next: both with shared trunk, and why food does not follow.

## Stop rules

- If plain PPO fails Stage 1: stop and debug before running anything else.
- If no design in Stage 2 improves the response measures: the fault is not in these switches; go to structure.
- If a feature costs compute and shows no effect in Stage 2: remove it from training until there is a reason to
  bring it back.
