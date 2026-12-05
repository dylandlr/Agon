# T-22  Stop computing brains for slots with nobody in them

| | |
|---|---|
| Stage | debt — needed only if training with births returns |
| Fixes | C-1, C-2, L-4 (second half) |
| Depends on | — |
| Changes `code_version` | yes |
| Size | medium |

## Why

In `society30`, 64 networks run every tick for about 8 living agents. Stage 1 avoids this by having
no empty slots, and continuous worlds grow their slots as needed, so nothing in the research path
needs this ticket. It is here because the cost is large and the cure is known.

## Steps

1. In `ppo_multi.env_step`: per world, take the indices of up to `K` living slots
   (`jnp.argsort(~alive)[:K]`, `K = cfg.active_slots`, default 0 = off = today's behaviour).
2. Gather observations, masks, carries and the per-slot parameters for those `K`; run the network on
   `K` lanes; scatter logits, values and carries back to `N` (dead slots get zeros and are masked as
   today).
3. Because parameters are per slot and worlds differ in who is alive, the gather is per world:
   `vmap` over worlds of a `vmap` over `K` active lanes, each lane applying its own slot's
   parameters. Measure before adopting: gathering `K` x 405k weights per world per tick may cost
   more than it saves. If it does, the cheaper form is to sort slots so the living come first and
   run a fixed prefix.
4. The learner's loss already masks dead steps; no change there.

## Tests

- With `active_slots = N` every output equals today's exactly.
- With `active_slots = 16` in a world with 8 alive, living agents' logits and values equal today's.
- More living agents than `K` is an error raised at the first such tick, not silent truncation.

## Done when

`preflight.py` shows the speed for `society30` at 64 slots with and without it.
