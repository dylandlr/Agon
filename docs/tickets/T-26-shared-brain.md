# T-26  A shared brain, as a test-bed condition beside own brains

| | |
|---|---|
| Stage | test bed — step A with G0, step B with G1 |
| Fixes | L-4 (tests it directly); `DESIGN.md` §7 (Dyl's answer of 2026-11-28) |
| Depends on | T-01, T-02, T-04; step A also T-12's chosen defaults; step B also T-13's runs |
| Changes `code_version` | yes (`lifesim/ppo_multi.py`, `scripts/train_phase2.py`) |
| Size | small to build, medium to run |

> **Part of this ticket runs first as an arm of the merged screen**, [`../G0_SCREEN.md`](../G0_SCREEN.md)
> (`experiment.py g0`): whatever the existing flags can express, against one shared baseline. The
> comparison written below, with its own baseline and order, is superseded for those arms. The
> steps that need new code are the second screen.

## Why

Each brain in stage 1 learns from one-eighth of the experience. A brain shared by all eight learns
from all of it. That is the single cleanest test of whether the amount of experience per brain is
what holds learning back (L-4), because nothing else changes: same world, same reward, same seeds.

It was ruled out earlier. It is now wanted as a condition: "a test bed condition unless we can
actually make it work". Own brains stay the main line and the research claim. This ticket also
settles the "maybe" on the species prior (`DESIGN.md` D-2): pooling experience is only worth
building into the main line if this ticket shows that pooling helps.

Half of it already exists. `--share-trunk` ties the encoder, memory and world model across agents
and leaves the policy, value, message and trust heads each agent's own
(`ppo_multi._tie_trunk`, `tests/test_shared_trunk.py`). `experiment.py validate` has had a
`caveman_shared_trunk` condition since November; whether it finished is one of the things T-03
reads. There is no fully shared brain.

## Outcome

Three arms that differ only in how much of the brain is shared, compared on the same seeds, at G0
scale first and at G1 scale only if the first separates them.

| arm | flag | what is shared |
|---|---|---|
| `own` | — | nothing (the main line) |
| `shared_trunk` | `--share trunk` | encoder, memory, world model |
| `shared_all` | `--share all` | every weight |

## Steps

1. **One setting in place of the boolean.** `MAConfig.share: str = "none"` with `none`, `trunk`,
   `all`. Keep `share_trunk: bool` as a property that is true for `trunk` and `all`, so nothing that
   reads it changes. Flag `--share {none,trunk,all}`; `--share-trunk` stays and means
   `--share trunk`.
2. **Tie every leaf under `all`.** Give `_is_trunk` and `_tie_trunk` a `scope` argument: under
   `all`, every leaf with a leading agent axis is tied, not only those named in `TRUNK`. Three
   places use the tie and all three must take the scope:
   - `init`: `_copy_trunk_from_first` copies agent 0's weights for the tied scope;
   - `tied(grads)`: the mean gradient over agents who learned this round;
   - `scaled(updates, lrs)` and the `keep` mask on the pending path: a tied leaf moves at the
     population's mean learning rate and moves for everyone whenever anyone learned.
3. **Say what the shared arms change besides data.** Record these in the ticket's result, because
   each is a difference from `own` that is not "more experience":
   - learning rate, discount and imitation weight come from each slot's founder genes
     (`lrs_of`, `gammas_of`, `social_w`). Under `all` there is one brain, so the tied leaves use the
     population mean rate. The discount stays per agent inside `gae`. Log the mean and spread.
   - a shared brain can still tell agents apart, because each agent's own traits are in its
     observation. Check that this is so by reading `observe()`; if own genes are not in the
     observation, say so, because then `shared_all` is one policy for eight different bodies.
   - imitation copies a neighbour who has the same weights. Run all three arms with the imitation
     setting chosen in T-07 and state it.
4. **Step A, at G0 scale (local GPU).** Kind `testbed_share` in `experiment.py`: `stage1`, the
   defaults chosen at G0, 3 seeds, 2e6 slot-steps, 4 worlds, `--probe-every 5`, the three arms.
   Tabulate with `ablation_table.py --baseline own --metrics probe.thirst_dP probe.hunger_dP
   value.unshaped_ev probe.entropy mean_age_at_death survival_score_per_world_day agent_sps`.
   Run this whether or not G0 passed. If G0 failed, this is the run that says whether more
   experience per brain would have rescued it.
5. **Step B, at G1 scale, only if step A separates the arms.** "Separates" means a shared arm's
   `probe.thirst_dP` or `mean_age_at_death` differs from `own`'s with an interval excluding zero.
   Then run the better shared arm for 3 seeds at 1e8 slot-steps on the G1 config and put it through
   `gate.py g1` unchanged.
6. **Read the result by this table and write it into `MEASUREMENT.md`.**

   | step A or B shows | reading | what happens |
   |---|---|---|
   | shared arms no better than `own` | experience per brain is not the limit at this scale | species prior dropped; L-4 lowered |
   | `shared_trunk` better, `shared_all` no better than it | seeing and remembering is what lacks data; choosing does not | species prior, if built, pools the trunk only |
   | `shared_all` better than both | everything lacks data | species prior worth building; put to Dyl |
   | a shared arm passes G1 and `own` does not | a shared brain works where own brains do not | put to Dyl before anything moves to the main line |

## Tests  (extend `tests/test_shared_trunk.py`)

- `share="none"` and `share="trunk"` give the same parameters after two updates as today's
  `share_trunk=False` and `share_trunk=True` (stored arrays, tolerance 1e-6).
- `share="all"`: after two updates every leaf with an agent axis is identical across agents
  (largest difference 0), on both learner paths (window and pending).
- `share="all"`: agents with different observations still choose different actions (the tie is on
  weights, not on outputs).
- `--share-trunk` and `--share trunk` produce the same argument hash (T-02), so old runs resume.

## Done when

Step A's table is in `MEASUREMENT.md` with one of the four readings named, and step B has either
been run or been skipped for the stated reason.

## If it goes wrong

- A shared arm is slower per step than `own`: it should not be, since the tie is a mean over an
  axis that already exists. If `agent_sps` drops by more than a tenth, the tie is being applied
  inside the per-agent loss and belongs outside it.
- `shared_all` does better only on `survival_score` and not on the probe: it has found one habit
  that suits every body. That is the "one policy for eight bodies" case in step 3, not learning from
  more data.
