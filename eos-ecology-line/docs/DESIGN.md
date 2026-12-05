# Agon: Eos — research-version design (2026-11-28)

This is the plan that answers [`REVIEW.md`](REVIEW.md). Work items are in
[`tickets/`](tickets/README.md). Finding ids (L-1, O-2, …) refer to the review.

## 0. The short version

The world works: scripted agents survive in it and fill it. The learning does not: trained agents
live 114 days, do not reliably drink more when thirsty than when full, and no child has ever grown
up. (One run drinks 2.9x more when full. Three others are flat or slightly right; review §2.9a.)

The review found that this is not one fault. Three separate things each prevent learning, and until
today none of them had been looked at:

1. **Each brain learns from very little.** Seven-eighths of the compute goes to empty slots, and
   what is left is split 64 ways.
2. **What a brain copies from its neighbours is mislabelled.** Every copied example arrives tagged
   "you are starving and dying", because the neighbour's hidden needs are filled in with zeros.
3. **The part of the brain that sees and remembers is not trained by the agent's own choices.** It
   is trained to predict itself. Whether that harms it is not shown: a small test (review §2.7)
   found no benefit from switching the self-prediction off.

The plan is to stop running the full society before a single agent can keep itself alive. It has
four stages. Each has a gate that must pass before the next begins, and every gate is a number
compared against a control across several seeds.

```mermaid
flowchart LR
  G0["G0  The learner works<br/>hours, your own GPU<br/>does behaviour depend on need?"]
  G1["G1  Individuals survive<br/>8 founders, no births<br/>beats the scripted reflex"]
  G2["G2  The band persists<br/>continuous worlds, inherited brains<br/>children grow up"]
  G3["G3  Society is measured<br/>each claim against its control"]
  G0 --> G1 --> G2 --> G3
  G1 -. course deliverable .-> CORE["core: reward sharing<br/>alpha x food x seeds"]
```

## 1. What the research version has to show

**Goal.** Agents with their own brains, rewarded only for surviving, that (1) learn to keep
themselves alive, (2) persist as a population across generations through inheritance, and (3) show
social behaviour that nothing in the reward pays for — measured so that a reviewer can tell it from
luck.

| | research question | answered at | primary measure |
|---|---|---|---|
| RQ1 | Can an agent with its own brain learn need-dependent survival from survival reward alone? | G1 | survival in agent-years against random, untrained and scripted baselines; whether acts depend on needs |
| RQ2 | Does a founder band outlast its founders when brains and genes are inherited? | G2 | children reaching fertility; replacement rate; time to extinction |
| RQ3 | Which social behaviours appear without being rewarded, and do they survive their controls? | G3 | grouping, sharing, kin care, learning by watching, communication, rank — each against a named control |
| RQC | (CSCE 642) How does sharing reward across a group change survival and cooperation? | after G1 | the existing `core` design: alpha {0, 0.5, 1} x food {1.0, 0.4} |

**Kept as given.** Survival is the only reward. On the main line every individual has its own
brain and no weights are tied between living agents. No language models in the loop.

**Changed on 2026-11-28 (your answer).** A shared brain is no longer ruled out. It is a test-bed
condition (T-26), run beside the main line on the same seeds, and it moves to the main line only if
it is measured to work where own brains do not.

**Not in the research version.** 1-minute ticks, the 250x250 map, caves, minerals and metals,
taming, staged injuries, combat by body part, narration. They stay in the code and in the showcase
presets. None of them is switched on in a research run until G1 has passed, because every one adds
inputs and actions to a learner that cannot yet use the ones it has.

## 2. Decisions

Each decision names what it settles, the evidence, what was rejected, and what would overturn it.
**Status** says whether it is confirmed or still rests on a ticket.

### D-1  Research runs use 30-minute ticks. Shorter ticks are for show.

- **Why.** At 1-minute ticks a 1e8 run covers 0.3 of a generation, and the learner switches to a
  path that takes at most one gradient step per rollout (O-4, L-3). The questions here are about
  generations.
- **How.** New presets `stage1` and `stage2` on the `society30` world. `experiment.py` refuses a
  research kind on a preset with ticks under 30 minutes unless `--allow-fine-ticks` is given.
  `probe` is renamed `showcase`.
- **Rejected.** Fixing the 1-minute learner path first. It is real work (T-23) and buys nothing for
  RQ1–RQ3.
- **Overturned if** a research question turns out to need sub-half-hour behaviour.
- **Status.** Confirmed by arithmetic (review §2.2).

### D-2  Stage 1 trains founders only: 8 slots, 8 adults, no births.

- **Why.** With no empty slots, the same compute gives each brain 8x the experience: 12.5M steps at
  1e8 instead of 1.56M (L-4). It also removes a contradiction: once a child is born, one slot holds
  different people in different replica worlds, so "one individual, B parallel lives" is only true
  of founders (review L-13).
- **How.** `stage1`: 8 slots, 8 founders, 25-year clock, 16–32 worlds. Reproduction stays switched
  on, because that is where biological time is scaled (review O-6), and conception is set to zero.
  I first wrote that full slots would be enough to stop births. That holds only until the first
  founder dies: the freed slot could take a newborn, who would get a dead stranger's brain (L-7).
  Found while building T-01; the preset sets `conception_per_bio_year=0`.
- **Not the main line, now a condition (your answer, 2026-11-28).** A brain shared across agents
  was ruled out and is now a test-bed condition (T-26): shared trunk with own heads, and fully
  shared, against own brains on the same seeds. It is also the cleanest test of L-4, because a
  shared brain gets eight times the experience per weight with nothing else changed.
- **Fallback: "maybe" (your answer).** If G1 fails at 12.5M steps per brain, the next option is a
  *species prior*: one network trained on pooled experience, copied once into every founder, after
  which every individual's weights are its own. It is not adopted and not ruled out. T-26 decides
  whether it is worth building: if the shared arms survive and own brains do not, data per brain is
  the limit and the species prior is the way to keep individual brains. If the shared arms fail too,
  pooling is not the answer and the species prior is dropped.
- **Status.** The 8x is arithmetic. Whether 12.5M steps is enough is what G1 measures. For scale:
  Phase 1's single pooled network reached 81% alive at tick 500 after 5M steps, on a much smaller
  observation.

### D-3  Brains are inherited, and only where an individual is one individual.

- **Why.** In training a newborn takes over the slot's weights: random if the slot is new, a dead
  stranger's otherwise (L-7). Selection never touches behaviour.
- **How.** Generations happen only in continuous worlds (one world, never reset), which already
  copy a parent's brain into the child. Research runs use `--inherit innate`: the child gets the
  brain its parent was *born* with, plus mutation. What a parent learned in life can then reach a
  child only by being watched — which is what keeps "culture" and "inheritance" separable in RQ3.
  The learner is changed to read learning rate, discount and imitation weight from the individual
  now alive, not the slot's founder (L-8).
- **Known gap.** Founders start aged 18–35, so the inherited brain has never been a child. Whether
  newborns cope is part of what G2 measures. If they do not, stage 1 gets founders of mixed ages
  (T-19).
- **Rejected.** Inheriting learned weights (`--inherit parent`). It would let learning leak through
  the genome and make every culture measurement uninterpretable.
- **Status.** Mechanism exists and is tested in `continuous_world.py`. Its effect is unmeasured.

### D-4  Learning by watching is switched off in stage 1 and rebuilt before stage 3.

- **Why.** The copied examples carry zeros for the neighbour's needs, which the network reads as
  extreme need (L-1, review §2.6). Imitation supplies a third of the policy head's gradient when a
  neighbour is visible 8% of the time. It has never been ablated.
- **What the evidence now says (review §2.9a).** Three trained runs with imitation on do not show
  inverted drinking, so this defect is not sufficient to cause it. The one ablation with the right
  sign is retention off (one seed, one rollout of three carrying the result). T-07 therefore crosses
  imitation with retention instead of testing imitation alone.
- **How.** Stage 1 runs with `--imitation 0`. T-07 measures the damage (default against off against
  a corrected input, each with retention on and off) with the need-dependence probe. For stage 3 the
  first option is no cloning at all: an auxiliary loss that predicts what a visible neighbour does
  next, with the `social_learning` gene as its weight, leaving it to survival reward whether the
  agent uses what it sees. Two published results point that way (Ndousse et al. 2021; Cultural
  General Intelligence Team 2023; relayed, not re-read by me). A corrected cloning input is the
  alternative. `social` against `solitary` is the experimental factor, as `culture` already
  intends (T-20).
- **Rejected.** Leaving it on and hoping a better critic outvotes it.
- **Overturned if** T-07 shows no difference in need-dependence between on and off.
- **Status.** The input defect is confirmed in code. Its effect on behaviour is a hypothesis until
  T-07.

### D-5  What the world model may shape is measured before it is changed; imagination is off in stage 1.

- **Why.** 81% of the trunk's gradient comes from the world model predicting the agent's own next
  belief, 0.01% from the policy (L-2). I proposed that the trunk satisfies that loss by going flat.
  The small test in review §2.7 did not support it: with the loss off, the trunk used fewer
  dimensions and carried the needs no better. So the share is a fact and the harm is a question.
  Separately, the imagination loop costs 36 dynamics evaluations per decision while its weight stays
  at zero (L-10). That is a cost argument and does not depend on the first one.
- **How.** A switch for what the world model is allowed to shape: `full` (today), `grounded` (reward
  and own-needs predictions shape the trunk; self-prediction trains only the dynamics network) or
  `none`. Imagination becomes a build-time switch and is off in stage 1. The default stays `full`
  unless T-08 measures a gain from changing it.
- **Overturned if** T-08 at run scale shows `grounded` or `none` beating `full` on the survival
  part of the critic's fit or on need-dependence.
- **Status.** Gradient shares are measured. At small scale (review §2.7, one seed, 80 updates)
  `full` was no worse than `none`. Run scale is T-08.

### D-6  The critic gets the standard equipment.

- **Why.** No return normalisation, a 0.2 cap on its own change per update, input only through the
  memory state, and minibatches of one 128-step stretch (L-5, L-6). Eight need values predict
  remaining lifetime at R² 0.709; a random trunk at 0.110.
- **How.** Running normalisation of returns; value clipping off; the eight needs wired straight
  into the value head; minibatches that mix all worlds; the hazard head on (L-11). Each is a flag,
  introduced one at a time against the same seeds (T-09, T-11).
- **Added from the literature check.** Observation normalisation and recomputing advantages on each
  pass, both recommended by Andrychowicz et al. 2021 on continuous control. Observations here are
  already within about [−1, 2] with small spreads (review §2.9f), so normalising would magnify
  inputs, not tame them. Both go in as conditions, expected to help by the paper and unproven here.
- **Status.** Each is common practice; none has been measured here.
- **How it is judged, and why not on explained variance alone (L-15).** The reward's shaping term
  makes the critic's target contain `−W`, current well-being with the sign flipped. A critic can
  score well by learning only that, and once it has, the shaping signal is cancelled out of the
  policy's advantages. Wiring the needs straight into the value head is the change most likely to do
  exactly this, since `W` is a simple function of the needs. So each piece is judged on
  `value.death_auc_gain` (T-27: does the critic rank who is about to die better than well-being
  alone), on the need-dependence probe and on survival. A piece that raises logged explained
  variance and lowers either of the last two is rejected. I first named `value.unshaped_ev` here;
  an untrained critic scores 0.91 on it (L-17), so it is a diagnostic and not a judge.

### D-7  Sleep learning is an experimental factor, not the default, until G1 passes.

- **Why.** It decides how much of each step is learned. At initialisation in the §2.5 probe only 29%
  of experience counted. That is a further cut to a learner already short of data, and a retention
  loss on top pulls each policy toward its own past (L-9).
- **How.** Stage 1 baseline is `--no-sleep-learning`. Sleep learning is a named condition in the
  stage 1 matrix. It becomes the default again if it does not cost survival at equal compute.
- **Status.** Its cost is unmeasured. A `caveman_no_sleep_learning` condition is defined; if it ran in November it has not
  been read (T-03); T-10 runs the same question on `stage1`.
- **From the literature check.** No published reinforcement-learning result supports weighting
  updates by simulated sleep; the nearest work is on forgetting in supervised learning (relayed).
  The retention loss is the one November ablation with a result in the right direction when removed
  (review §2.9a), so it moves to the front of G0 inside T-07. One objection in the report does not
  apply: deaths are not muted, because a life that ends in the window is learned in full.
- **A defect found on the way (L-16).** The entropy floor cuts the bonus above its target. T-10
  makes it one-sided before any floor condition is run.

### D-8  The discount stays at 0.997 for stage 1 and is tested, not assumed, afterwards.

- **Why.** Thirst, hunger, cold and predators all kill inside the 6.9-day horizon, so stage 1 does
  not need more. Winter preparation and child-rearing do (O-1).
- **How.** T-15 compares 0.997 with 0.9995 (a 42-day horizon, one full year of seasons) after G1.
  The shaping discount is tied to the learner's so the shaping stays loop-proof.
- **Status.** Arithmetic for the need; open for the remedy.

### D-9  The kin reward is your decision before stage 2 (§7).

It pays for relatives' survival whether or not the agent can see them (O-2). In stage 1 it is zero
because founders are unrelated and nobody is born.

### D-10  Every claim is a comparison across seeds.

- Three seeds screen. Five decide a gate. Ten before a result is written up as a finding.
  Agarwal et al. 2021 report that bootstrap intervals are good "for as few as N=10 runs" and
  under-cover at three; five is not reported. Their figures pool runs across many tasks and this
  project has one, so even ten is the floor, not a guarantee. In practice: a gate that passes at
  five seeds gets five more before its number goes into the thesis; one that fails does not.
- A three-seed "interval excludes zero" is provisional and is never the last word on a default.
- Report the interquartile mean with a bootstrap 95% interval over seeds.
- Survival is reported as the share alive at a fixed day in evaluation rollouts, or agent-years
  over a fixed horizon. `mean_age_at_death` is not used: it counts only those who died (E-7).
- Gates are written as "exceeds control X with the interval excluding zero", never as a bare number.
- Each run records its full argument set; the harness refuses to resume a run whose arguments
  differ in any way (C-7).
- Results are tabulated by one script from `history.json`, never by hand (T-03).

### D-11  The need-dependence probe is logged in every run.

A fixed set of real observations is saved when a run starts. Every few updates each brain is shown
them with one need set low and then high, and the log records how much the chance of the matching
act moves (thirst → drink or seek water; hunger → eat or seek food; cold → seek shelter) and how
much the value moves. It answers "does behaviour depend on need?" in seconds, where a decision
check needs a finished run (T-04). It is the instrument for G0.

Two readings in the log were found to mislead (review §2.7) and are replaced alongside it. Policy
entropy is averaged over the brains that learned something, because the existing figure counts
every absent brain as zero. The critic's fit is also reported with well-being added back
(`value.unshaped_ev`). Read with the existing figure it shows whether the critic is still
untrained or has learned only the shaping term. Neither judges the critic (L-17); T-27 adds the
figure that does.

### D-12  Nothing new is switched on until the stage before it has passed.

Caves, staged injuries, grounded language, writing, archetypes and the rest each widen the input or
the action space. They are added one at a time after G1, each as a condition against the stage 1
baseline.

## 3. Stages and gates

| gate | config | budget | passes when (all, across 5 seeds unless stated) |
|---|---|---|---|
| **G0** learner works | `stage1`, 8 slots, 4 worlds | ≤ 2e6 slot-steps; 3 seeds per screening condition, 5 for the gate run; local GPU | need-dependence probe (thirst and hunger) above the untrained network's, interval excluding zero; `value.death_auc_gain_far` not below 0 for the last fifth of updates (T-27: a clearly negative value means the critic learned only the shaping term and cancelled it; this is a floor, since well-being alone already ranks who dies within two days at about 0.93 and leaves a good critic little to add; explained variance in either form is not used, L-17); policy entropy on the probe's waking observations above 1.0 nat (the log's own `entropy` counts absent brains as zero and cannot be used, L-9) |
| **G1** individuals survive | `stage1`, 8 slots, 16–32 worlds | 1e8 slot-steps per seed | survival in agent-years above `reflex_cold`'s; thirsty-minus-full drinking above the untrained network's (which is already +0.022, review §2.9a); flee rate above random's; at least half the founders alive at day 480 in 600-day evaluation rollouts (the least that makes replacement possible, review §2.3; not `mean_age_at_death`, E-7) |
| **G2** band persists | 5 continuous worlds, 16 founders, `--learn --inherit innate`, 3,000 days | — | in at least 3 of 5 worlds a child born there reaches fertility; population at day 1,200 at least the founder count |
| **G3** society measured | continuous worlds, 5 replicates per arm | — | each behaviour reported with its control and interval (§4); no pass/fail — this is the result |

If a gate fails, the response is to find out why at that stage. It is never to move on.

**G0 starts with one merged screen** ([`G0_SCREEN.md`](G0_SCREEN.md)): nine arms and an untrained
reference on `stage1`, each one change from a shared baseline, three seeds. It replaces running
T-07, T-08, T-10, T-11 and T-26 one after another, each with its own baseline. What it finds
decides which new learner code is worth building for the second screen.

## 4. What is measured at G3, and against what

| behaviour | measure (already in `scripts/`) | control |
|---|---|---|
| grouping | time in company, winter huddling (`society.py`) | positions shuffled between agents within a world |
| sharing | gifts per 1,000 ticks, to kin and non-kin | relatedness labels shuffled |
| kin care | orphan survival, nursing, provisioning by relatedness | relatedness labels shuffled |
| learning by watching | time for newcomers to reach adult survival | `solitary` arm (imitation off) |
| communication | information a message carries about the world; listener behaviour change (`language_poc.py`, `analysis.py`) | `--msg-frozen` and channel off |
| rank | dominance linearity and steepness (`hierarchy.py`) | win/loss outcomes permuted |
| traditions | between-world differences that persist (`culture.py`) | same map and founders, different histories (already the `culture` design) |

## 5. Artifacts this design adds

| artifact | where | what |
|---|---|---|
| presets `stage1`, `stage2` | `lifesim/presets.py` | the research configs (D-1, D-2) |
| run identity | `scripts/experiment.py`, `runs/registry.jsonl` | argument hash per run, one line per run started (D-10) |
| probe block in each log row | `history.json` → `probe` | need-dependence and trunk health (D-11) |
| ablation table | `scripts/ablation_table.py` → `ablations.md` | every condition under a root, by seed, with intervals |
| gate report | `scripts/gate.py` → `gate_G*.json` | pass/fail per criterion with the numbers behind it |
| protocol | `docs/PROTOCOL.md` | seeds, intervals, what counts as a result |
| preflight | `scripts/preflight.py` | memory estimate and measured speed for a config on this machine, before any long run |

## 6. Compute

| stage | size | per seed | 5 seeds |
|---|---|---|---|
| G0 | 8 slots x 8 worlds, 2e6 slot-steps | **8 min of training on the RTX 5070, measured** (below); the screen's 27 full runs take about 4 h | — |
| G1 | 8 slots x 32 worlds, 1e8 slot-steps | about 4.7 h on an A100 **if** speed per lane matches the 64x4 run (5,900 slot-steps/s) — unmeasured for this shape | about 24 A100-hours |
| G1, seeds 5–9 | the same, run only if the gate passes at five (D-10) | the same | about 24 more |
| stage 1 matrix | 6 conditions x 3 seeds at 3e7 | ~1.4 h each on the same assumption | ~25 A100-hours |
| G2 | 5 continuous worlds x 3,000 days | unmeasured | — |

Eight slots need about 1.5 GiB per update (`MEASUREMENT.md` §5c), so stage 1 should fit a 12 GB
RTX 5070. `preflight.py` (T-05) confirms that and measures speed before anything long is started.
No number in this table is a promise until it has.

**Measured on the RTX 5070, 2026-11-30** (`preflight.py --preset stage1 --worlds 8 16 32 64`,
`code_version` `63300ddd75f3`, WSL2, 7.6 of 11.9 GiB free because Windows held the rest, no
`--agent-chunk`, probes off):

| worlds | XLA estimate GiB | ran | slot-steps/s | per brain/s | 1e8 takes | 2e6 takes |
|---|---|---|---|---|---|---|
| 8 | 2.8 | yes | 4,009 | 501 | 6.9 h | 8 min |
| 16 | 5.3 | no: out of GPU memory (an allocation of 4.66 GiB in the update) | — | — | — | — |

32 and 64 were not tried; the script stops at the first count that fails. The 16-world estimate
was inside the 85% margin and the run still ran out, so on this card too the estimate is below the
real peak (T-05). The A100 rows above remain unmeasured. For scale only: G1 at 8 worlds on this
card would be 6.9 h per seed, about 35 h for five, if its speed holds for 1e8 steps.

## 7. Decisions that are yours

**Answered on 2026-11-28.**

| question | your answer | what it changed |
|---|---|---|
| Species prior as the fallback if G1 fails (D-2): one pooled network copied into every founder once, individual from then on | "maybe" | Stays a fallback, neither adopted nor ruled out. T-26's result says whether to build it. |
| A shared brain | "sounds fun"; a test-bed condition unless it can be made to work | Added as T-26. Own brains stay the main line and the research claim (RQ1 is about an agent with its own brain). If a shared arm passes a gate that own brains fail, that comes back to you before anything moves. |
| Sleep learning (D-7) | a test-bed condition unless it can be made to work | No change: it was already a tested condition (T-10) and not the default. |

I took your second and third answers to be about the shared brain. The third fits sleep learning
equally well, and the outcome is the same under either reading. If you meant the second as an answer
about the kin reward, say so.

**Still open.**

1. **The kin reward** (D-9). Agents are paid for relatives' survival even when they cannot see
   them. Keep it all-knowing, make it depend on what the agent perceives like every other feeling
   about others, or drop it and leave kin care to the `kin_care` gene? Until you choose, T-17
   builds the switch and today's behaviour stays the default.
2. **1-minute ticks** (D-1). Set aside for research runs. If the showcase matters for the course
   deadline, T-23 moves up.

**Raised on 2026-11-29: sleep in stages, with a loop of its own (REM).** Written up as T-28 and
filed as a feature request for later (your words, 2026-11-30) — backlog, not the second screen. Three of its four parts already exist in some form — the memory sorting is
built (sleep-gated consolidation, surprise-weighted replay, the long-term store), the emotional part
exists only in the body (sleep removes stress; nothing reprocesses an emotional memory), and the
problem-solving part has its pieces in the wrong place (the world model imagines at decision time,
never offline). Sleep itself has no stages: depth saturates two hours in and stays flat. The block
is that T-28 extends two mechanisms whose effect on behaviour has never been measured, and both are
arms of the G0 screen (`plain`, `wm_off`). Read the screen first.

## 8. Risks

| risk | sign | response |
|---|---|---|
| 12.5M steps per brain is still too few | G1 fails with G0 passing | T-26 says whether pooling experience helps; if it does, the species prior (§7, "maybe"); or halve the brain's input (drop language and mind map in stage 1) |
| fixing imitation and the world model does not restore need-dependence | G0 fails | the probe localises it: trunk carries needs but policy ignores them → policy side; trunk does not carry them → representation side |
| newborns cannot cope with an adult's brain | G2 fails on infant deaths | mixed-age founders in stage 1 (T-19) |
| every fix helps a little and none is decisive | stage 1 matrix shows small, overlapping effects | more seeds on the two largest; do not stack unmeasured changes |
| speed at 8 slots is far below the estimate | preflight | fewer worlds, longer wall-clock; the design does not depend on the number |

## 9. What is confirmed, and what is not

| claim | status |
|---|---|
| 88% of compute goes to empty slots; 8 slots gives 8x per brain | confirmed (arithmetic) |
| 1-minute presets get ≤ 1 gradient step per rollout | confirmed (code) |
| imitation feeds needs as zero | confirmed (code) |
| imitation is 36.5% of the policy head's gradient at 8% visibility | confirmed at initialisation, one seed |
| world model is 81% of the trunk's gradient | confirmed at initialisation, one seed |
| what those two do to the trunk and to need-dependence over the first updates | measured at small scale, one seed (review §2.7): no effect on need-dependence in 80 updates in any condition, so the imitation question is untouched; self-prediction off did **not** help the trunk |
| the logged `entropy` counts absent brains as zero | confirmed (code, and correlation 0.94 to 0.96 with agents alive) |
| a critic that fits `−W` cancels the shaping signal, and explained variance rewards it | confirmed (algebra; `tests/test_shaping_cancels.py` on the learner's own `gae`) |
| adding well-being back (`unshaped_ev`) gives a figure the critic can be judged on | **overturned the same day** — an untrained critic reads 0.91 (stage 1 smoke run). Replaced by T-27 |
| the T-27 check reads zero for an untrained critic | confirmed (unit test, exactly; and −0.009 over 24 deaths on stage 1 with learning off) |
| the T-27 check can show a *good* critic | **not confirmed** — well-being alone ranks who dies within two days at about 0.93 in training windows, so the ceiling is a few hundredths. It is a floor in G0, and the whole-lifetime version in T-12 is the one that could show it |
| that cancellation will happen in training once the critic improves | **not confirmed** — T-09 states it as a prediction |
| switching imitation off restores need-dependent behaviour | **not confirmed** — T-07 |
| re-routing the world model lets the trunk carry needs | **not supported** at small scale; open at run scale — T-08 |
| the critic changes raise explained variance | **not confirmed** — T-09 |
| 12.5M steps per brain is enough to pass G1 | **not confirmed** — G1 |
| stage 1 fits and runs at useful speed on 12 GB | **not confirmed** — T-05 |
| newborns survive with an adult-trained brain | **not confirmed** — G2 |
| each decision against the published literature | folded in (review §2.9). Supported: 8 slots and a shared-brain comparison (L-4), innate inheritance (D-3), the critic changes as things to test, replacing cloning with prediction of others, more seeds. No support found for sleep-weighted updates or the retention loss. I verified two of the papers myself (Andrychowicz 2021, Agarwal 2021) and Wiewiora 2003; the rest are relayed from the report, which marks several of its own citations as from memory |
| the defining symptom is inverted drinking | **overturned** — one run of four; the failure is no reliable need-dependence (review §2.9a) |
| removing the retention loss restores need-dependence | **not confirmed** — one training seed, one rollout of three carrying it; T-07 |
