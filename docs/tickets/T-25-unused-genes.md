# T-25  Every heritable trait either does something or is removed

| | |
|---|---|
| Stage | debt |
| Fixes | O-5 |
| Depends on | not during a gate run |
| Size | small |

## Steps

1. `critical_period` is sampled, inherited and mutated, and nothing reads it. Either implement what
   its comment says — the learning rate decays over that many ticks of the individual's life
   (`lr_i = lr0 · lr_scale_i · exp(−age_i / critical_period_i)`, read from the living individual in
   the continuous world's learner) — or delete the field. Deleting changes the genotype's length
   and so makes old `population.pkl` files unreadable; implementing does not.
2. `novelty` and `social_reward`: state in `genotype.py` what each does under `reward_mode =
   "survival"` (`social_reward` scales loneliness stress; `novelty` is unused there) and correct the
   two comments that say "unused until Phase 2".
3. `tests/test_genotype_used.py`: for every field of `Genotype`, assert that some file under
   `lifesim/` or `scripts/continuous_world.py` reads it, with an explicit allow-list for any that
   are deliberately inert. A new unused gene then fails a test.

## Done when

The test passes with an empty allow-list, or every entry in it has a one-line reason.
