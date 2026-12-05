# Agon: Eos — full review (2026-11-28)

Branch `measurement`, head `bec7b85`, `code_version` `cbb6f706e03f`. This document maps every moving
part, works through the system with numbers, and lists what is wrong or missing. The redesign that
answers it is in [`DESIGN.md`](DESIGN.md); the work items are in [`tickets/`](tickets/README.md).
[`MEASUREMENT.md`](MEASUREMENT.md) stays the record of run diagnosis.

**How each claim is labelled.** A wrong number that looked right has already cost this project a
cycle, so every finding carries the kind of evidence behind it:

| label | meaning |
|---|---|
| **measured** | I ran it today and the script is in `scripts/` |
| **prior** | measured earlier and recorded in `MEASUREMENT.md` or `claude/research/` |
| **code** | read directly from the source, with file and line |
| **arithmetic** | follows from the configuration by calculation |
| **hypothesis** | a mechanism that fits the evidence and has not been tested |

Nothing labelled *hypothesis* should be treated as a cause until its ticket has run.

---

## 1. The moving pieces

```mermaid
flowchart TB
  subgraph WORLD["World  (lifesim/env.py, 4,062 lines)"]
    S[State: terrain, plants, animals, weather, fire,<br/>bodies, needs, genes, kinship, memory of others]
    STEP["step(): weather, movement, strikes, animals, gathering,<br/>eat/drink, social acts, disease, temperature, metabolism,<br/>damage, psychology, ageing, reproduction, fire, ecology,<br/>mind map, sentiments, attachment, reward"]
    OBS["observe(): 11x11x64 window + 924 other numbers = 8,668"]
    S --> STEP --> S
    S --> OBS
  end
  subgraph BRAIN["One brain per slot  (lifesim/policy.py, 404,971 weights)"]
    ENC["conv x3 on the window, Dense(64) on the rest"]
    GRU["GRU(128): memory"]
    POL["policy head: 84 actions + 60 aim"]
    MSG["message head: 8 symbols x 32"]
    VAL["value head"]
    WM["world model: next belief, reward, own needs<br/>imagines 6 actions x 6 ticks, weight 'trust'"]
    ENC --> GRU --> POL & MSG & VAL & WM
    WM -. nudges logits by trust .-> POL
  end
  subgraph LEARN["Learner  (lifesim/ppo_multi.py)"]
    ROLL["rollout: T ticks x N slots x B worlds"]
    GAE["GAE: advantages and value targets"]
    LOSS["loss per brain: PPO + value + entropy<br/>+ imitation + world model + retention (+ hazard)"]
    SLEEP["sleep: each step's weight = deep sleep that followed it"]
    ROLL --> GAE --> LOSS
    SLEEP --> LOSS
  end
  OBS --> ENC
  POL & MSG --> STEP
  STEP -- reward --> ROLL
  LOSS -- "Adam, per-brain learning rate" --> BRAIN
  subgraph HARNESS["Harness  (scripts/)"]
    TR[train_phase2.py] --> EXP[experiment.py: validate, gate, core, probe, culture ...]
    EXP --> CW[continuous_world.py: one world, never reset,<br/>brains inherited, lives recorded]
    CW --> AN[diagnose, decision_check, hierarchy, culture, society, narrate]
  end
  LEARN --- TR
```

### 1.1 Parts and their sizes

| part | where | size | what it does |
|---|---|---|---|
| World | `lifesim/env.py` | 4,062 lines; `step()` is ~1,700 lines in one function | one tick for every agent at once, pure JAX, copied across B replica worlds |
| Config | `lifesim/config.py` | 879 lines, several hundred dials | every rate is set at 30-minute ticks and rescaled for other tick lengths |
| Presets | `lifesim/presets.py` | 4 | `society30` (64 slots, 8 founders, 32x32, 30-min ticks), `society` (16 slots, 250x250, 1-min ticks), `tribe`, `realtime` |
| Genes | `lifesim/genotype.py` | 27 traits | body, temperament, learning rate, discount, moral sentiments; inherited with mutation |
| Brain | `lifesim/policy.py` | 404,971 weights each | see the diagram; GRU 98,816, `feat_dense` 59,200, `win_dense` 36,992, message head 33,024, world model ~60,000 |
| Observation | `env.observe` | 8,668 numbers | 7,744 window + 8 own needs + 128 other body/time/weather + 532 heard/read symbols + 256 mind map |
| Actions | `env.py` | 84 + 60 aim + 8x32 symbols | includes four whole skills in the "caveman" slate: `seek_water`, `seek_food`, `flee`, `seek_shelter` |
| Reward | `env._survival_reward` | — | +0.01 per 30-min tick alive, −1 on death, the change in felt well-being (potential-based), feelings about others, and a kin term |
| Learner | `lifesim/ppo_multi.py` | 967 lines | recurrent PPO, one network per slot, plus imitation, world model, sleep weighting, retention |
| Social learning | `lifesim/social.py` | 105 lines | who watches whom, and what the watcher is allowed to see |
| Trainer | `scripts/train_phase2.py` | 390 lines | builds the config, runs updates, writes `history.json` |
| Experiments | `scripts/experiment.py` | 591 lines | named experiment kinds, resume, staleness guard |
| Continuous world | `scripts/continuous_world.py` | 857 lines | one world with no resets, optional learning, brain inheritance |
| Analysis | `scripts/*.py` | ~4,000 lines | diagnosis, decision checks, hierarchy, culture, society, narration, playback |
| Tests | `tests/` | 45 files, 375 tests | hours on 2 CPUs; CI runs only on pull requests and `main` |

### 1.2 How a training run flows

1. `init` samples N genotypes and N independent networks, and resets B worlds with the same N
   individuals in each. A slot is one individual living B parallel lives.
2. `update` rolls every world forward T ticks. Each tick: observe, run all N networks, sample an
   action and a message, step the world.
3. `learn_core` computes advantages per brain, chooses one visible neighbour per step to imitate,
   weights every step by the sleep that followed it, and takes gradient steps per brain.
4. A world that ends (everyone dead, or the 25-year clock) is replaced from a pool of fresh worlds.
5. After training, `continuous_world.py` puts the trained brains in one world that never resets.
   Only there are brains inherited by children; only there can generations accumulate.

Two learner paths exist and they are not equivalent (finding L-3):

| | 30-minute ticks (`society30`) | shorter ticks (`society`, `tribe`, `realtime`) |
|---|---|---|
| path | "window" | "pending" |
| gradient steps per rollout | 4 epochs x 4 minibatches = 16 | **at most 1**, and none unless the agent slept or died in the window |
| algorithm it amounts to | PPO | A2C with GAE (ratio is 1, clipping never binds) |

---

## 2. Working through it with numbers

### 2.1 What the objective can see — *arithmetic*

The discount is 0.997 per 30-minute tick. One tick is worth `0.01`, death is `−1`.

| quantity | value |
|---|---|
| horizon `1/(1−γ)` | 333 ticks = **6.9 game days** |
| return range | `0.01/(1−γ) + 1` = 4.333 |
| weight of an event 1 day ahead | 0.866 |
| 7 days ahead | 0.364 |
| 32 days ahead | 0.0099 |
| one season cycle (40 days) ahead | 0.0031 |
| a child reaching adulthood (600 days) ahead | 2.6e-38 |
| GAE credit half-life (`γλ` = 0.947) | 12.8 ticks = 6.4 hours |

So the return tells an agent to stay alive for about the next week. Nothing a season away, and
nothing about raising a child, has any gradient through reward. Those can only come from selection
— and selection cannot reach behaviour, because brains are not inherited in training (L-7).

### 2.2 How much each brain gets to learn from — *arithmetic*

"Agent-steps" counts slots, alive or not. Budget = slots x worlds x ticks.

| preset, worlds | budget | ticks per world | game time | generations (600 d) | updates | gradient steps per brain | steps of its own life per brain | compute on empty slots |
|---|---|---|---|---|---|---|---|---|
| society30, 4 | 1e8 | 390,528 | 8,136 d | 13.6 | 3,051 | 48,816 | 1.56e6 | **88%** |
| society30, 16 | 1e8 | 97,536 | 2,032 d | 3.4 | 762 | 12,192 | 1.56e6 | 88% |
| society (1 min), 24 | 1e8 | 260,352 | 181 d | **0.30** | 1,356 | **1,356** | 6.25e6 | 50% |
| society (1 min), 8 | 1e7 | 77,952 | 54 d | 0.09 | 406 | 406 | 6.2e5 | 50% |
| society30, 4 | 1e9 | 3,906,176 | 81,379 d | 136 | 30,517 | 488,272 | 1.56e7 | 88% |

Three things follow.

- **A founder brain sees about 1.5 million steps of its own life in a full `society30` run.** Each
  brain has 405,000 weights and an 8,668-number input. The October audit reached the same figure
  from the run itself (12.5M alive steps over ~8 brains).
- **Seven of every eight units of compute go to slots with nobody in them.** 64 slots, about 8 alive.
- **At 1-minute ticks a 1e8 run covers 0.3 of a generation and gives each brain 1,356 gradient
  steps.** No child born in such a run can grow up, and no brain can be trained in that many steps.

With 4 worlds a minibatch is one world's 128-step stretch for that one brain: 128 consecutive,
correlated samples, with the advantage normalised to unit variance inside those 128.

### 2.3 Can a population replace itself? — *arithmetic on prior measurements*

A child is fertile at 15 biological years = 600 game days. Trained agents live 114 days on average.

| quantity | value |
|---|---|
| chance of living 600 days at a mean life of 114 days (constant hazard) | **0.5%** |
| shortest gap between births (30 d gestation + 80 d nursing infertility) | 110 days |
| most births a founder aged 18 / 26.5 / 35 can have before 45 | 9.8 / 6.7 / 3.6 |
| mean life needed for replacement at 5 births per woman | ≥ 655 days |
| at 7 births per woman | ≥ 479 days |

Lives have to get five to six times longer before a second generation is possible at all. A scripted
band does survive and fill the world, so the world allows it; the learned behaviour does not reach it.

### 2.4 Where a tick's time goes — *measured* (`scripts/probe_tick_profile.py`)

`society30`, 64 slots, 2 worlds, CPU. Ratios are the point; a GPU shifts them toward the world step.

| part | ms per tick | share |
|---|---|---|
| all 64 networks, one forward pass | 64.5 | 52% |
| world step | 49.7 | 40% |
| building observations | 9.4 | 8% |
| resetting a world | 3.1 per world | negligible |

A second run, from the repo copy of the script, gave 110.1 ms a tick split 48% / 39% / 13%. CPU
timings on this two-core machine move by about a tenth between runs. The split is the finding: the
networks and the world step are of the same size, and observation is small.

The networks run for all 64 slots every tick whether or not anyone is in them, and each forward pass
includes the world model imagining 6 actions for 6 ticks — 36 extra dynamics evaluations — while its
weight on the decision ("trust") has stayed at about zero in every run on record.

### 2.5 Which loss actually trains which part — *measured* (`scripts/probe_grad_shares.py`)

The total loss is a weighted sum, so switching one weight off and differencing the gradients
isolates that term exactly. The learner's own "pending" store holds the raw per-brain gradient, so
this uses the real loss with nothing reimplemented. 8 founders, 2 worlds, 64 ticks, `society30`
world, at initialisation, one seed. Re-run from the repo copy of the script on 2026-11-28: every
share below reproduced to the digit.

Share of each part's gradient (by squared norm):

| loss term | trunk (encoder + memory) | policy head | message head | value head |
|---|---|---|---|---|
| world model | **81.4%** | — | — | — |
| value | 18.6% | — | — | 100% |
| policy gradient | **0.01%** | 63.5% | 43.2% | — |
| imitation | 0.0% | **36.5%** | **56.8%** | — |
| entropy bonus | ~0 | ~0 | ~0 | — |

- **The part of the brain that sees and remembers is trained almost entirely by the world model's
  self-prediction, a fifth by the value loss, and not at all by the policy.** RMS gradient norms on
  the trunk: world model 0.0998, value 0.0477, policy gradient 0.00125.
- **Imitation supplies over a third of the policy head's gradient while a neighbour was visible in
  only 8.2% of steps.** Per watched step it is far stronger than the agent's own experience. Its
  direction agrees with the policy gradient in some brains and opposes it in others (cosine −0.19 to
  +0.46 across the eight).

Limits: initialisation only, one seed, eight founders. The shares move during training. The
structure — which term reaches which part — does not, because it is set by the wiring.

### 2.6 What imitation is given to copy — *code* (`lifesim/social.py:76-99`)

The watcher's network is run on the demonstrator's observation, restricted to what the watcher could
see. The restriction keeps time and weather and multiplies everything else in the body block by
zero. That zeroes the demonstrator's food, water, energy and health, along with everything else
private: sleepiness, stress, pain, inventory, what it heard and its mind map.

In this network's input coding, zero on food, water, energy and health does not mean "unknown". It
means starving, dehydrated, exhausted and dying. So every imitation example teaches: *in a state of extreme need,
do whatever the neighbour just did*, whatever the neighbour's own needs were.

This has never been switched off in a training run. `experiment.py validate` has eleven conditions
and none of them is `--imitation 0`.

*Hypothesis:* this is why the trained policy drinks 2.9x more often when full than when thirsty
(`MEASUREMENT.md` §0). It is a specific mechanism that predicts the specific symptom, and it is
untested. Ticket T-07 tests it.

**Weakened the same day (§2.9a).** That symptom is one run of four. The baseline run is flat, and a
run with imitation on and retention off drinks more when thirsty. So the input defect is real and
is not enough, by itself, to invert drinking. T-07 now tests imitation and retention together.

### 2.7 What the first updates do to the trunk — *measured, small scale* (`scripts/probe_trunk_health.py`)

The real learner on the `society30` world: 8 founders, 2 worlds, 64-tick rollouts, seed 0, CPU, 25
minutes per condition. Three conditions: today's defaults, world-model loss off (`wm_coef=0`),
imitation off (`imitation_coef=0`). Each got about 80 updates, which is about 650 gradient steps and
4,200 to 5,700 ticks of own experience per brain. Every fourth update each brain is shown the same
256 real observations with its memory reset.

**This is one seed per condition and the first few minutes of learning. It tests no ticket.** It is
here because it changed the design in three places, listed at the end.

| reading on the fixed observations | start | defaults | world-model loss off | imitation off |
|---|---|---|---|---|
| variance of the memory state (`h_var`) | 0.00009 | 0.00020 | 0.00186 | 0.00051 |
| dimensions the memory state uses, of 128 (`h_rank`) | 5.76 | 2.97 | 1.89 | 2.45 |
| the eight needs read back from it, held-out R² (median) | 0.807 | 0.729 | 0.756 | 0.817 |
| spread of the critic's output (`v_sd`) | 0.005 | 0.046 | 0.058 | 0.053 |
| chance of drinking or seeking water, thirsty minus full (`thirst_dP`) | 0.0000 | −0.0001 | 0.0000 | −0.0001 |
| critic's output, full minus thirsty (`thirst_dV`) | +0.0008 | −0.0027 | −0.0043 | −0.0085 |
| policy entropy, nats | 2.820 | 2.795 | 2.761 | 2.794 |

"Start" is the untrained network. The other columns are the mean of the last six readings.

1. **It says nothing about need-dependence, in either direction.** The chance of drinking moved by
   0.0001 when thirst was changed, and entropy on the fixed set moved by 0.03 to 0.06 nats. The
   policy had barely changed in any condition. The imitation hypothesis of §2.6 is exactly as
   untested as before, and T-07 still has to run at G0 scale.
2. **Switching the world-model loss off did not help the trunk.** The memory state used fewer
   dimensions over time in all three conditions, and fewest with that loss off (1.89 against 2.97).
   The needs could be read back equally well either way (0.756 against 0.729). So the mechanism this
   review proposed under L-2 — the trunk satisfies self-prediction by going flat — has no support
   here. The 81% gradient share stands as measured. What it does to learning is unknown.
   - A caution on `h_rank`. It is a participation ratio, so one direction growing large lowers it
     even if nothing is lost. With the loss off the variance grew twentyfold while the needs stayed
     readable, which fits one direction growing. `h_rank` falling is not, by itself, a collapse.
3. **The logged `entropy` is mostly a head count** — *code + measured*. `agent_loss` returns each
   brain's entropy averaged over the steps it learned from. A brain that was dead for the whole
   window, or alive with nothing yet slept on, has none and returns 0. `total_loss` then takes a plain mean over all brains
   (`ppo_multi.py`, `ents.mean()`), zeros included. Across the three runs the logged figure
   correlates with the number of agent-steps alive at 0.94 to 0.96. It read 1.8 to 2.9 nats in
   windows where all eight agents were alive in both worlds, and 0.08 to 0.19 in windows where
   an eighth of the agent-steps were. On the fixed observations the same policies sat at 2.76 to
   2.82 throughout. In a 64-slot run with eight to twenty alive, the log under-reports by the empty
   share. This is the mechanism behind L-9.
4. **The sign of `thirst_dV` was mislabelled in the probe.** I had written "above zero means the
   critic values water". That is wrong under this reward. The shaping term pays
   `γ·W(after) − W(before)`, so the return from a state contains `−W(state)`, and the correct
   critic output is the survival value *minus* current well-being. (Exactly so when the agent's
   discount equals `shaping_gamma`, 0.997; with `trait_gamma` on, patience genes move it slightly.)
   Going from water 0.1 to 0.9 raises well-being by 0.24
   (`wellbeing_scale 0.5 × need_weight 0.6 × (0.99 − 0.19)`), so shaping alone asks for
   `thirst_dV = −0.24` before any survival effect. The critic moved −0.003 to −0.009: the right
   direction, and 1% to 4% of that size. The quantity to read is `thirst_dV + 0.24`. The critic was
   furthest along with imitation off; one seed.
   - **This reaches further than the probe** — *arithmetic, checked numerically*. Write
     `u = V + W`. Every one-step error under the shaped reward with critic `V` equals the one-step
     error under the unshaped reward with critic `u`. `tests/test_shaping_cancels.py` pins this on
     the learner's own `gae`, with deaths and cut-offs in the data. Two things follow.
     - Logged explained variance counts fitting `−W` as success. A critic that knows `−W` and
       nothing about survival scores above 0.8 on the logged figure in the test (0.93 at the
       death rate these runs showed) and exactly 0 on the survival part
       (`1 − Var(target − V) / Var(target + W)`).
     - Once the critic has fitted `−W`, shaping is gone from the advantages. The policy no longer
       hears that drinking when thirsty felt better. That signal exists only while the critic has
       *not* absorbed `W`. `W` is a simple function of what the agent sees, so it is likely to be
       the first thing an improved critic learns. That last step is a prediction (T-09).
     This is the known equivalence between potential shaping and value initialisation
     ([Wiewiora 2003](https://www.jair.org/index.php/jair/article/view/10338)). It is finding L-15.
5. **Explained variance cannot be read at this size.** It swung between +0.98 and −12 in windows
   where an eighth of the agent-steps were alive. Medians over the last 40 updates were 0.80, 0.83 and 0.79.
6. **Deaths.** Mean life was about 9 days (414 to 448 ticks) in both halves of the defaults run and
   the world-model-off run. With imitation off it was 7.4 days in the first half (69 deaths) and
   11.7 in the second (35 deaths). That is the only condition where it moved, and it is one seed with
   a few dozen deaths per half. It is not a result.

What this changed in the design:

- **D-5** no longer assumes the self-prediction loss is harmful. T-08 keeps `full` unless a measured
  gain says otherwise.
- **T-04** logs entropy over the brains that learned something, reports `dV` with well-being added
  back, and adds `value.unshaped_ev`.
- **Gate G0, T-08 and T-09** stop judging the critic on logged explained variance. I first moved
  them to `value.unshaped_ev` (then called `survival_ev`). **That was wrong too (L-17):** an
  untrained critic scores 0.91 on it. They are judged on `value.death_auc_gain` (T-27). T-09 states the prediction that wiring needs straight into the critic raises the logged
  figure while taking the shaping signal away from the policy.

### 2.8 Memory — *prior and code*

- 64 slots at `society30` need about 12 GiB for one update without `--agent-chunk`.
- The `society` preset at 8 worlds and `--agent-chunk 4` asked for one 4.01 GiB block and failed on a
  12 GB RTX 5070 under WSL, where JAX was first handed only 3.84 GiB.
- `train_phase2.py --memory-report` compiles one update and prints XLA's own memory estimate without
  running anything. It has been in the trainer all along.

### 2.9 What the literature check and the November logs add — *checked where I could*

A research pass read the published work behind decisions D-2 to D-10 and went through the run logs
on Drive. It is a secondary source. Below, **mine** means I opened the file or ran the code today;
**report** means I am relaying it and have not checked it.

**(a) The headline symptom was one run of four** — *mine: three `decision_check_*.json` files read
from Drive today, plus the one already in `MEASUREMENT.md`*.

| trained policy (code version) | drinks when thirsty | drinks when full | difference | per evaluation rollout | alive at end |
|---|---|---|---|---|---|
| `caveman_dangerous_predators` (f5550) | 0.082 | 0.234 | **−0.152** | not split | 0.50 |
| `caveman` (37813) | 0.100 | 0.104 | −0.004 | −0.044, +0.032, −0.018 | 17 of 24 |
| `caveman_entropy_floor` (f4498) | 0.119 | 0.116 | +0.003 | −0.082, +0.034, +0.053 | 10 of 24 |
| `caveman_no_retention` (37813) | 0.150 | 0.043 | **+0.107** | +0.032, +0.149, +0.027 | 20 of 24 |
| untrained network | 0.066 | 0.044 | +0.022 | +0.037, +0.008, +0.014 | 8 of 24 |
| random actions | 0.061 | 0.059 | +0.002 | +0.090, +0.056, −0.001 | 3 of 24 |

- "Drinks 2.9 times more when full" is the first row only. The baseline `caveman` is flat. The
  accurate statement of the failure is **no reliable dependence on need**, not an inverted one.
- An untrained network already shows +0.022, because "full" ticks include many with no water in
  reach. So these rates carry an availability effect. The probe in T-04 does not: it shows the same
  observation with only the need changed.
- `caveman_no_retention` is the only trained policy clearly above the untrained figure. The pooled
  +0.107 comes mostly from one rollout of three (386 of its 481 thirsty ticks); the other two sit
  at the untrained level. One training seed. It is a lead, and the best one on record.
- All four had imitation switched on. So imitation with zeroed needs does not by itself invert
  drinking, and the hypothesis in §2.6 is weaker than I wrote it.

**(b) The "entropy coefficient ten times too low" is the head count again** — *mine, measured*
(`scripts/probe_log_headcount.py`). The
report found `entropy_coef` logged at 0.0003 to 0.0005 against a setting of 0.005 and suspected the
code that adapts it. With the floor off there is no adapting: each brain's value is exactly 0.005
or, with no learned step, exactly 0, and the log averages over all brains. In 14 updates with 8
founders and 2 worlds, the logged value times 8 / 0.005 came out as 8, 8, 8, 7, 5, 4.5, 4.5, 3, 5.5,
5, 5, 4.5, 3.5, 6.5: whole and half brains, as it must with two minibatches. Entropy per learning
brain was 1.3 to 2.9 nats throughout while the log fell to 0.50. A logged 0.00034 in a 64-slot run
means about 7% of brains had anything to learn from in that window.

**(c) `watched_fraction` is diluted the same way** — *code*. It is `(demo_w > 0).mean()` over every
slot and step, empty slots included. The report's "imitation touches 1% to 4% of steps" is that
diluted figure. With all eight slots filled it read 0.082 in the gradient probe (§2.5) and ranged
from 0.04 to 0.47 across updates in the §2.7 runs (mean 0.13 over the last 20 of the defaults run).

**(d) The entropy floor also takes the bonus away** — *code*, finding L-16. With a target set, the
coefficient is `ent_coef × exp(clip(10 × (target − entropy), −4, 4))` per step. Above the target the
exponent is negative, down to `e⁻⁴`: the bonus is cut to 1.8% of its setting whenever entropy is 0.4
nats or more above the target. The report says the November floor runs used a target of 0.4. That
figure was chosen against a log that under-read. In my 8-founder runs entropy per learning brain was
1.3 to 2.9. If the November runs were anywhere near that, their "entropy floor" removed nearly all
of the entropy bonus and tested no floor at all.

**(e) Three things in the report I checked and do not accept.**

- "Sleep weighting gives the steps before a death almost no weight, because the dead never sleep."
  `consolidation_weights` gives a life that ends in death inside the window full weight.
- "Imitation is too rare to matter." See (c).
- "Accept the critic when explained variance passes 0.5." Under this reward that can be met by
  learning well-being alone (L-15).

**(f) Observations are already in a narrow range** — *mine, measured* (same script): 1,600 observations from one
world under random actions. The window part lies in [−0.44, 2.0] and the rest in [−1.15, 1.26]. No
input has a standard deviation or a mean above 1. Typical spread is small (median 0.08 and 0.14),
and 3,220 of 7,744 window inputs and 819 of 924 others did not vary at all in the sample. So
observation normalisation would not tame large numbers here. It would magnify small ones.

**(g) What the published work says, and where it lands.**

| point | source | checked by | lands in |
|---|---|---|---|
| "Always use observation normalization and check if value function normalization improves performance." No value-loss clipping. A wide value network sharing no layers with the policy. Recompute advantages once per pass over the data. | [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990), five MuJoCo control tasks | me (part of the page) | T-09 gains two conditions. It is continuous control with small networks, so it is a reason to test, not a result for this learner. |
| Percentile bootstrap intervals are good "for as few as N=10 runs"; "with 3 runs, bootstrap CIs underestimate the true 95% CIs". Five is not reported. | [Agarwal et al. 2021](https://arxiv.org/abs/2108.13264) | me (part of the page) | D-10: three seeds screen, five decide a gate, ten before a result is written up. |
| Independent learners placed beside experts did not learn from them until an auxiliary loss predicting the next state was added. Imitation-trained agents transferred poorly. | Ndousse et al. 2021 | report | T-20 step 3 becomes the first option, not the fallback. |
| Cultural transmission learned from environment reward alone, given memory, an expert who sometimes leaves, and an attention loss on the other agent's position. | Cultural General Intelligence Team 2023 | report | T-20, same. |
| Cloning an action that depends on state the cloner cannot see makes it latch onto the wrong cause. | de Haan et al. 2019 | report | supports L-1 as a defect; says nothing on how large the effect is here. |
| Controllers learned within a lifetime, weights not inherited, and learning still sped up across generations. | Gupta et al. 2021 | report | agrees with D-3 (`--inherit innate`). |
| One shared PPO network needed on the order of 1e8 to 1e9 steps for basic survival skills in a Crafter-like world. | Matthews et al. 2024 (Craftax) | report | supports L-4. Stage 1 gives each brain 1.25e7. |
| Mean age at death counts only those who died, so it is biased. | report's own reading of the logs | me (by definition of the field) | finding E-7; the G1 criterion that used it is replaced. |

**(h) The November ablations** — *report*. The 22 November batch (`intel_d23dd987b2ec`) ran out of
memory in `jit_update` asking for 9.21 GiB before logging a row. Two logs were read and three more
are the same size to the byte. That batch held the heritable-sharing, staged-conditions and higher
entropy-floor conditions, so none of those has ever run. The runs that did finish are one seed each
across three code versions. This answers most of E-3; T-03 still has to parse the three history
files too large for the report to read.

---

## 3. Findings

Severity: **A** blocks the research goal; **B** distorts results or wastes most of the budget;
**C** is debt that will bite later.

### 3.1 Learner

| id | sev | evidence | finding | ticket |
|---|---|---|---|---|
| L-1 | B | code + measured | Imitation feeds the demonstrator's needs as zero, which the network reads as extreme need, and supplies 36.5% of the policy head's gradient at 8% visibility. Never ablated in training. Lowered from A: three other trained runs with imitation on do not show the inverted drinking this was proposed to explain (§2.9a). | T-07, T-20 |
| L-2 | B | measured | The trunk is trained 81% by the world model's self-prediction and 0.01% by the policy. Whether that harms it is not shown. The proposed mechanism (a belief that does not vary is the easiest to predict) got no support in §2.7: with the loss off the trunk used fewer dimensions, not more, and carried the needs no better. Lowered from A. | T-08 |
| L-3 | A | code + arithmetic | Any preset with ticks under 30 minutes takes the "pending" path: at most one gradient step per rollout, none without sleep or a death in the window. 1,356 steps in a 1e8 run. | T-23 |
| L-4 | A | arithmetic + prior | 1.5M steps of own experience per 405k-weight brain; 88% of compute spent on empty slots. | T-01, T-22 |
| L-5 | B | code | The critic has no return normalisation, clips its own change at 0.2 raw units per update, and reads only the memory state. Prior: the 8 needs predict remaining lifetime at R² 0.709, a random trunk at 0.110. | T-09 |
| L-6 | B | arithmetic | With 4 worlds a minibatch is one 128-step stretch per brain, and advantages are normalised inside it. Noise is rescaled to unit size 16 times per rollout. | T-09 |
| L-7 | A | code | Brains belong to slots. A newborn in a never-used slot starts with random weights; otherwise it takes over a dead stranger's. Selection acts on 27 genes and never on behaviour. | T-16 |
| L-8 | B | code | The learner reads learning rate, discount and imitation weight from the slot's founder genes, not from the individual now living there. Children's learning genes are ignored. | T-16 |
| L-9 | B | prior, corrected | The October audit read policy entropy as collapsing to 0.07 nats of 4.4. `experiment.py` now records that this was a logging error ("a collapse to 0.07 nats that never was; the true entropy is ~1 to 2 nats"). The logged figure is still hard to read: it averages over learned steps, which include sleeping agents with one or two actions allowed. In today's probe it fell 2.9 → 0.5 in eight updates while entropy on a fixed set of waking observations stayed at 2.82. The cause is now known (§2.7 item 3): a brain with no learned step in the window is averaged in as zero, so the figure tracks how many agents are alive (correlation 0.94 to 0.96). `entropy_coef` and `watched_fraction` are averaged the same way and under-read for the same reason (§2.9b, c). So whether policies stop exploring is unknown, and the logged number cannot be a gate. Separately, a retention loss pulls each policy toward its own past and imitation pulls it toward its neighbours; neither effect has been read. | T-04, T-07, T-10 |
| L-10 | B | code + measured | The world model runs 36 imagined steps inside every forward pass, for every slot, every tick, while its weight on decisions is ~0. | T-08 |
| L-11 | C | code | `--hazard-coef` exists and is tested but has never run at scale. | T-11 |
| L-12 | B | measured | Sleep weighting decides what share of each step is learned. In the gradient probe it was 29% at initialisation (`learned_share` 0.287). That is a further cut to a learner already short of data, and its cost has never been compared with plain PPO on the same seeds. | T-10 |
| L-13 | A | code | "One individual living B parallel lives" is only true of founders. After the first birth a slot holds different people in different replica worlds, born to different parents, sharing one brain. Training with births has no coherent notion of an individual. | T-16 |
| L-14 | B | code | Founders start aged 18 to 35, and in a continuous world a newborn inherits a parent's brain. So no brain is ever trained on the life it is then asked to live: adult brains have never been children, and the slot brains that were trained on childhood are never inherited. | T-18, T-19 |
| L-15 | B | arithmetic + measured | Explained variance, the metric three tickets and gate G0 were to be judged on, rewards the critic for learning `−W` (current well-being with the sign flipped), which says nothing about survival. And a critic that has learned `−W` cancels the shaping signal in the policy's advantages (§2.7 item 4). So "improve the critic's fit" and "keep the dense signal" pull against each other, and the logged number cannot tell them apart. In the §2.7 runs the critic had fitted 1% to 4% of it, so the signal was still reaching the policy. | T-04, T-09, T-12 |
| L-16 | B | code | The entropy "floor" is two-sided. Above the target it cuts the bonus, to 1.8% of its setting at 0.4 nats over. The November floor runs reportedly set the target at 0.4, against a log that under-read; if real entropy was near the 1.3 to 2.9 measured here, those runs removed the entropy bonus. `validate` now sets 1.5 and 2.0, which still cut the bonus whenever entropy is above 1.9 or 2.4 (§2.9d). | T-10 |
| L-17 | A | measured | **No number in the log can certify the critic.** Its target is its own output plus a short advantage, so explained variance is `1 − var(advantage) / var(output + advantage)` and rises with any high-variance output. The repair I proposed the same day (`unshaped_ev`: add well-being back) reads 0.91 for an untrained critic on stage 1 and would have let gate G0 pass at initialisation. The pair separates "untrained" (low, high) from "learned only the shaping term" (high, low) and nothing more. Found by the first stage 1 smoke run of T-04. | T-27 |
| L-18 | B | measured | Felt well-being alone ranks who dies within a day at 0.91 to 0.96 and within two days at 0.79 to 0.93 (stage 1; random actions and an untrained network; 16 and 24 deaths). Near-term death is written on the body. So a critic has little to add inside a 128-tick window, and no in-training figure at this horizon can show a good one. What it could add is foresight over many days, which only whole-lifetime evaluation rollouts can check. | T-12, T-27 |

### 3.2 Objective and world

| id | sev | evidence | finding | ticket |
|---|---|---|---|---|
| O-1 | A | arithmetic | The objective sees 6.9 days. A season is 40 days and a generation is 600. Nothing slow has a gradient. | T-15 |
| O-2 | B | code (`env.py:3923-3929`) | A kin term pays every agent for each living relative and charges `−relatedness` at a relative's death, "seen or not". It is the one reward the agent cannot observe, it contradicts the rule in `_survival_reward` that others are felt only through what one perceives, and one living child is worth half of one's own survival stream (1.67 against 3.33). It puts noise the agent cannot explain into every value target. | T-17 |
| O-3 | A | arithmetic + prior | Mean life 114 days against 600 to fertility: 0.5% reach adulthood. The persistence gate cannot pass until survival improves about sixfold. | T-13, T-18 |
| O-4 | B | arithmetic | At 1-minute ticks game time is 30x more expensive. A generation costs 3.3e8 slot-steps on 16 slots x 24 worlds. The emergence question cannot be asked at that tick length on this budget. | T-01 |
| O-5 | C | code | `critical_period` is a heritable gene that nothing reads. `novelty` and `social_reward` only matter in the other reward mode or through stress. | T-25 |
| O-6 | C | code (`config.py:799`) | Biological time is scaled inside `with_reproduction()`. Without reproduction, `--days-per-bio-year` is accepted and has no effect on lifespan: a year of age stays 286 ticks and founders die of old age within about 250 days. | T-01 |

### 3.3 Compute and engineering

| id | sev | evidence | finding | ticket |
|---|---|---|---|---|
| C-1 | B | arithmetic | 88% of network and observation work is for empty slots (same root as L-4). | T-01, T-22 |
| C-2 | B | measured | Half a tick is network forward passes on CPU; the imagination loop is inside them. | T-08, T-22 |
| C-3 | B | prior | ~5,900 slot-steps per second on an A100 with 4 worlds: about 740 steps per second of agents actually alive. | T-05 |
| C-4 | C | code | `step()` is one 1,700-line function. It takes 53 s to compile on CPU and cannot be tested in parts. | T-24 |
| C-5 | C | prior | 375 tests take hours; there is no fast tier; CI does not run on this branch. | T-06 |
| C-6 | C | code | `history.json` is rewritten in full on every row. | T-06 |
| C-7 | B | code | `code_version` hashes code, not arguments. The staleness guard checks two arguments by name. Any other flag — `--imitation`, `--no-world-model`, `--seed` — can silently resume another condition's checkpoint in a shared root. | T-02 |
| C-8 | B | measured | XLA's memory estimate (`--memory-report`) was less than half of what a run needed: 3.3 GiB estimated for stage 1 at 2 worlds without chunking, and the run was killed with 7.2 GiB free (CPU). The estimate can rule a run out and cannot clear one. Separately, the trainer compiles twice, before the first update and again before the second, so any speed read from the first rows is low by half or more. | T-05 |
| C-9 | C | code | Resuming from a checkpoint older than the last logged row logged the rows in between a second time. Fixed with T-06 step 3. | T-06 |

### 3.4 Experiments and evidence

| id | sev | evidence | finding | ticket |
|---|---|---|---|---|
| E-1 | A | prior | Every diagnosis rests on one seed per condition, with no interval. | T-03 |
| E-2 | A | code | `experiment.py probe` runs the `society` preset: 1-minute ticks, the pending path. Everything diagnosed in `MEASUREMENT.md` ran on `society30` and the window path. They share neither the world nor the learner. | T-01 |
| E-3 | B | code + prior + report | `validate` defines eleven conditions (entropy floors, no retention, shared trunk, no world model, no sleep learning, blank slate, staged conditions, heritable sharing). Per the Drive audit (§2.9h) the 22 November batch crashed out of memory before logging anything, and the runs that finished are one seed each across three code versions. Four decision checks exist and are tabulated in §2.9a. | T-03 |
| E-4 | B | prior | No ablation has ever switched imitation off, and the world-model ablation has not been read. | T-07, T-08 |
| E-5 | C | code | `README.md` still opens with "Phase 1 implementation" and says reproduction does not exist. | T-06 |
| E-6 | A | measured (Drive) | The symptom the diagnosis was built around, "drinks 2.9x more when full", is one run of four. Across the four trained policies with a decision check, the difference between drinking when thirsty and when full is −0.152, −0.004, +0.003 and +0.107, against +0.022 untrained. The failure is no reliable need-dependence. A mechanism proposed to explain inversion explains one run. | T-07, T-12 |
| E-7 | B | code | `mean_age_at_death` averages over agents who died in the window and ignores those still alive, so it rises through a run for reasons that have nothing to do with surviving better. Gate G1's "lives long enough" was written on it. | T-13 |

---

## 4. Corrections to what I told you on November 23

1. **The A/B I gave you could not answer the question.** I handed you
   `experiment.py probe ... --hazard-coef 0.5` against a baseline. `probe` is the 1-minute `society`
   preset. Everything I had diagnosed was `society30`. On the preset I sent you to, each brain gets
   at most one gradient step per rollout — 406 in the run I sized for you — so neither arm could
   have learned enough to differ. The out-of-memory failure saved you a wasted night.
2. **I said nothing in the repo could size memory before a run.** `train_phase2.py --memory-report`
   does exactly that. I told you `benchmark.py` was the wrong tool and then failed to look for the
   right one.
3. **`MEASUREMENT.md` §0 says the remaining suspect is "one gradient step per sleep".** That
   describes the pending path. The runs it was written about used the window path, with 16 steps per
   rollout. The sentence is wrong for the data it sits under and has been corrected.
4. **I declared the list of local measurements empty.** It was not. The gradient shares in §2.5
   and the imitation input in §2.6 were both available from this machine, and both point at causes
   none of the four candidates covered.
