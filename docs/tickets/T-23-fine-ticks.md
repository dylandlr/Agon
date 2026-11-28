# T-23  Make the learner work at 1-minute ticks (showcase)

| | |
|---|---|
| Stage | debt — moves up if you choose so (`DESIGN.md` §7, still open) |
| Fixes | L-3 |
| Depends on | T-12 passed |
| Changes `code_version` | yes |
| Size | medium |

## Why

Below 30-minute ticks the learner keeps one gradient per rollout "pending" and applies it only in
proportion to sleep in that window: at most one Adam step per rollout, none in a waking window with
no death. A 1e8 run on the `society` preset is 1,356 steps per brain.

## Steps

1. Add `--consolidation window` as an accepted value at any tick length, with `memory_span` capped
   at the rollout length. This gives the 1-minute presets the same 16 steps per rollout as the
   research presets, at the cost of not waiting a full day for sleep.
2. Or keep sleep in charge of *how much* is learned without letting it decide *whether*: take
   `update_epochs` x minibatch steps on the current rollout as PPO does, and let the sleep earned in
   that window scale the learning rate of those steps.
3. Compare 1 and 2 against today's path on `society` with 8 slots and 8 worlds for 2e6 slot-steps,
   using the need-dependence probe.
4. Size it first with `preflight.py`; the `society` preset did not fit 12 GB at 8 worlds.

## Done when

A 1-minute run passes G0's criteria.
