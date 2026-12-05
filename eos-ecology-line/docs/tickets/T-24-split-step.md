# T-24  Break the world's 1,700-line step into parts that can be tested alone

| | |
|---|---|
| Stage | debt |
| Fixes | C-4 |
| Depends on | not during a gate run (it changes `code_version`) |
| Size | large |

## Steps

1. **Pin behaviour first.** `tests/test_golden_trajectory.py`: for three configs (`stage1`,
   `society30`, `society30` with `--underground`) and two seeds, roll 300 ticks with a fixed action
   stream and store a hash of every state field every 50 ticks. This test must pass unchanged at
   every later step.
2. Move one section at a time out of `step()` into `lifesim/world/<section>.py` as a pure function
   `(state_parts, cfg, key) -> state_parts`, in the order the sections already have: weather,
   movement, strikes, animals, gathering, eating, social acts, disease, temperature, metabolism,
   damage, psychology, ageing, reproduction, world dynamics, mind map, sentiments, attachment,
   reward. One section per commit; the golden test after each.
3. `step()` becomes the list of calls.
4. Record compile time before and after (53 s on CPU today).

## Done when

The golden test passes, `step()` is under 150 lines, and each section has at least one test that
calls it directly.
