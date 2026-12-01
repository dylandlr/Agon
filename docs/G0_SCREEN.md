# G0, first screen: does anything make behaviour depend on need?

One experiment, merged from six tickets, that runs with the flags the trainer already has.
`python scripts/experiment.py g0 --root <folder>`. It is a **screen**: three seeds, so it can say
"worth more seeds" or "no sign of an effect", and nothing more ([`PROTOCOL.md`](PROTOCOL.md)).

## What is in it

Every arm is the `stage1` preset (8 agents, no births, 30-minute ticks) with one change from
`base`, or two where the interaction is the question. Seeds 0, 1, 2. 2e6 slot-steps each.

| arm | flags added to `base` | the question | from |
|---|---|---|---|
| `base` | — | the reference | all |
| `imit_off` | `--imitation 0` | does copying neighbours (with their needs blanked) hurt? | T-07 |
| `noret` | `--retention-coef 0` | does the pull toward old habits hurt? The one November ablation with a result in the right direction | T-07 |
| `imit_off_noret` | both | do the two add up or overlap? | T-07 |
| `plain` | `--no-sleep-learning` | what does learning only what was slept on cost? | T-10 |
| `plain_imit_off` | `--no-sleep-learning --imitation 0` | the design's proposed stage 1 default, run as itself | D-4, D-7 |
| `wm_off` | `--no-world-model` | does the world model help or hurt the brain? | T-08 |
| `shared_trunk` | `--share-trunk` | is experience per brain the limit? Seeing and remembering get 8x the data | T-26 |
| `haz_0.5` | `--hazard-coef 0.5` | does predicting death directly help? | T-11 |
| `untrained` | `--lr 0`, 10 updates, probed on every one | what every reading says for a network that never learns | T-12 |

That is 30 runs: 27 full ones and 3 short ones.

## What to read

`python scripts/ablation_table.py --root <folder> --kind g0 --baseline base`

| reading | what it says | a real effect looks like |
|---|---|---|
| `probe.thirst_dP`, `probe.hunger_dP` | does the act follow the need | above `untrained` and above `base`, interval excluding zero |
| `value.death_auc_gain_far` | has the critic cancelled the shaping signal | clearly negative is the bad case; near zero says little (review L-18) |
| `survival_score_per_world_day` | do they live | above `base` |
| `entropy_live`, `probe.entropy` | are they still exploring | not collapsing toward 0 |
| `value.explained_variance` with `value.unshaped_ev` | untrained (low, high) or learned the shaping term only (high, low) | read as a pair, never as a score |

**The two predictions on record** (`tickets/T-07`): `imit_off` raises the probe over `base` if
copying is a cause; `noret` raises it if the November retention result was real. Each is written
down either way.

## How to read `plain`

Retention only exists under sleep learning, so `plain` removes sleep weighting **and** retention.
- retention alone: `noret` against `base`;
- sleep weighting alone: `plain` against `noret`;
- `plain` against `base` is both at once.

## How it was put together

The six tickets each defined their own comparison with their own baseline, to be run one after
another. This merges them. Where they disagreed, one side was chosen:

| the tickets disagreed on | chosen | why | what is lost |
|---|---|---|---|
| **The baseline.** T-07 varies from today's defaults; T-08 and T-10 vary from "whatever T-07 chose"; D-4 and D-7 want copying and sleep learning off | one shared `base` = the preset as it is, and every arm against it in one batch | one baseline serves five questions instead of three baselines run in sequence; and "today's defaults" is the only config with a history to compare against | the arms are not measured on top of each other's winners. Two two-factor arms cover the interactions that matter most (`imit_off_noret`, `plain_imit_off`); the rest wait for the second screen |
| **Order.** T-10 and T-08 were to follow T-07 | all at once | sequential screens cost a round trip each, and at three seeds none of them can pick a winner firmly enough to build on anyway | none, if the effects are roughly additive. If they are not, the second screen is where that shows |
| **Seeds.** T-07 three, T-12 five | three here | this is a screen. The gate run is one config at five seeds, chosen from this | an effect smaller than the seed-to-seed spread will not show |
| **What to judge on.** The tickets named `value.explained_variance`, then `value.survival_ev` | the probe and survival; the critic check only as a floor | both critic figures were found to be circular (L-15, L-17), and the replacement has a low ceiling (L-18) | a direct reading of whether the critic improved. That needs whole-lifetime rollouts (T-12) |
| **The untrained reference.** T-12 wanted it in the gate run | here as an arm, 10 updates | every reading needs it and it costs minutes | — |

## What is not in it, because it needs new code

The second screen, once this one has said where to look:

| arm | needs | ticket |
|---|---|---|
| copying with the watcher's own needs, or a neutral value, in place of zeros | `--imitation-hidden` | T-07 |
| world model that does not shape the trunk; imagination skipped | `--wm-shapes`, `--no-imagination` | T-08 |
| value normalisation, no value clip, needs wired to the critic, observation normalisation, advantages recomputed per pass | five flags | T-09 |
| an entropy floor that is a floor | `--entropy-floor-only` | T-10 |
| a fully shared brain | `--share all` | T-26 |

Not in the second screen either: **T-28** (sleep in stages, replay weighted by how a moment felt,
planning on stored situations during REM) is a feature request for later. It is listed here only
because this screen decides its fate: it extends the sleep machinery that `plain` tests and the
world model that `wm_off` tests, so if either arm says the machinery does not earn its keep, T-28
changes or goes.

## Before running it

1. `python scripts/preflight.py --preset stage1 --worlds 8 16 32` and take the world count it
   recommends. The default here is 4 worlds, which is safe and slow.
2. Cost: `27 x 2e6 / (slot-steps per second)` seconds, plus about a minute per run of compiling.
   At 5,000 slot-steps/s that is 3 hours; at 1,000 it is 15. The preflight gives the real figure.
   **On the RTX 5070 (2026-11-30): 8 worlds, 4,009 slot-steps/s, so 3.7 h of training plus about
   half an hour of compiling.** That speed was measured with probes off; the screen probes every
   5 updates, which adds time that has not been measured. 16 worlds ran out of memory.
   The world count also sets how many updates a run gets for its 2e6 steps (8 slots x worlds x 128
   ticks per update): 488 at 4 worlds, **244 at 8**. Every arm uses the same count, so arms stay
   comparable with each other, but a screen at 8 worlds is not directly comparable with one at 4.
3. One arm at a time: `--only K` (0 to 29; `K = 3·arm + seed`). Everything resumes, and a folder
   made under other flags is refused.

```
python scripts/experiment.py g0 --root runs/g0_<code version> --worlds <from preflight>
python scripts/ablation_table.py --root runs/g0_<code version> --kind g0 --baseline base
```

## What would change the plan

| the screen shows | then |
|---|---|
| some arm lifts the probe clear of `base` and `untrained` | two more seeds on that arm and on `base`; if it holds, it becomes the stage 1 default and the second screen is built on it |
| `shared_trunk` lifts it and nothing else does | experience per brain is the limit (L-4). T-26's fully shared arm and the species prior move up |
| nothing lifts it, in any arm | 2e6 steps may simply be too few for anything to show. Run `base` and the best-looking arm to 2e7 before concluding. The design does not survive "nothing moves at 2e7": that would mean the problem is in the reward or the world, not the learner |
| an arm's `death_auc_gain_far` is clearly negative | that arm's critic has cancelled the shaping signal; do not adopt it whatever its other numbers |
