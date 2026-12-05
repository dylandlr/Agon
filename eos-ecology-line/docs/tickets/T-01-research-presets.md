# T-01  Research runs get their own presets, and the wrong tick length is refused

| | |
|---|---|
| Stage | foundation |
| Fixes | O-4, E-2, L-4 (first half), C-1 |
| Depends on | — |
| Changes `code_version` | yes (`lifesim/presets.py`, `scripts/train_phase2.py`) |
| Size | small |
| Status | **done 2026-11-28**, with three changes from the text below (see "What was built differently") |

## Why

Everything diagnosed so far ran on `society30`. `experiment.py probe` runs `society`: 1-minute
ticks, a different world and a learner path that takes at most one gradient step per rollout. The
two were mixed up once already. And `society30` spends 88% of its compute on empty slots.

## Outcome

Two named presets for research, a harness that will not run a research experiment at the wrong tick
length, and a stage 1 config in which every slot holds a living founder.

## Steps

1. In `lifesim/presets.py` add, after `society30`:
   ```python
   # Stage 1 (docs/DESIGN.md D-2): founders only. 8 slots, 8 adults, so no compute goes to empty
   # slots and each brain gets 8x the experience of society30 at the same budget.
   # reproduction stays True ON PURPOSE: with_reproduction() is where biological time is scaled
   # (max_age). Without it a "year" of age is 286 ticks and founders die of old age in ~250 days.
   # conception_per_bio_year=0 is what stops births: full slots only do so until the first death.
   "stage1": dict(agents=8, founders=8, reproduction=True, reward_mode="survival",
                  grid=32, steps=128, encoder="conv", slate="caveman", world="living", world_model=True,
                  episode_years=25, days_per_bio_year=40.0, tick_minutes=30.0, conception_per_bio_year=0.0),
   # Stage 2 (D-3): the world the continuous runs start from. 16 founders, room to grow.
   "stage2": dict(agents=32, founders=16, reproduction=True, reward_mode="survival",
                  grid=32, steps=128, encoder="conv", slate="caveman", world="living", world_model=True,
                  episode_years=25, days_per_bio_year=40.0, tick_minutes=30.0),
   ```
2. In `scripts/experiment.py`:
   - add `RESEARCH_KINDS = ("validate", "gate", "core", "archetypes", "placed", "culture",
     "inheritance", "stress", "stage1", "g0", "g1")`;
   - after the preset is resolved in `main()`, if `args.kind in RESEARCH_KINDS` and
     `PRESETS[PRESET]["tick_minutes"] < 30` and not `args.allow_fine_ticks`, raise `SystemExit`
     with: *"`<kind>` is a research experiment and `<preset>` has `<m>`-minute ticks. Below 30
     minutes the learner takes at most one gradient step per rollout and a 1e8 run covers 0.3 of a
     generation (docs/REVIEW.md 2.2). Use --preset stage1 or society30, or pass --allow-fine-ticks."*
   - add the flag `--allow-fine-ticks` (store_true);
   - rename the `probe` kind to `showcase`. Keep `probe` as an accepted alias that prints one line
     saying it was renamed and why.
3. In `scripts/train_phase2.py`, where `env_cfg` is built: after `with_tick_minutes`, if
   `args.reproduction` is false and `args.days_per_bio_year != 1.0`, raise `SystemExit` explaining
   that biological time is only scaled when reproduction is on. This closes the trap in the comment
   above for every other caller.
4. Update the experiment-kind docstring at the top of `experiment.py`, and `README.md` "Running the
   experiments", to list the presets and say which are research and which are showcase.

## What was built differently

1. **Births are stopped by `conception_per_bio_year=0`, not by full slots.** The plan above assumed
   eight founders in eight slots leave no room for a child. That is true only while all eight
   live. A death frees a slot, and a child born into it takes over a dead stranger's brain (L-7).
   The trainer gained `--conception-per-bio-year`; `env.py` already never conceives at probability
   0 (`tests/test_reproduction.py` pins that).
2. **`gate` is not in `RESEARCH_KINDS`.** It trains nothing and only reads a root. Guarding it would
   have made `experiment.py gate --root X` fail on the default preset.
3. **`--only K` out of range is an error message**, not an `IndexError`.
4. The test "a 400-tick random roll logs no births" was dropped. Random actions almost never
   conceive in 400 ticks, so it would pass with conception on. The config-level test
   (`conception_prob == 0`) is the one that can fail.

## Tests  (`tests/test_presets.py`, new)

- `stage1` builds: `n_agents == 8`, `n_founders == 8`, `day_length == 48`, `year_length == 1920`,
  `max_steps == 48000`, `ticks_per_bio_year == 1920`.
- A 400-tick random-policy roll on `stage1` logs `born.sum() == 0`.
- `experiment.py core --preset society` exits non-zero and names `--allow-fine-ticks`.
- `experiment.py probe` still parses and maps to `showcase`.
- `train_phase2.py --days-per-bio-year 40` without `--reproduction` exits with the new message.

## Done when

- The five tests pass, plus `tests/test_lambda_guard.py` and `tests/test_tick_scale.py`.
- `python scripts/train_phase2.py --preset stage1 --worlds 2 --ticks 256 --out /tmp/s1` runs two
  updates and writes `history.json` with `births: 0`.
- `docs/MEASUREMENT.md` §5c names `stage1` as the config for RQ1.

## If it goes wrong

Adding presets changes `code_version`. No run exists at the current version, so nothing is
invalidated; say so in the commit.
