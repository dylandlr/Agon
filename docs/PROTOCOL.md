# Agon: Eos — how a result is reported

One page. It exists because every diagnosis before 2026-11-28 rested on one seed per condition with
no interval, and two of them were wrong. `scripts/ablation_table.py` enforces what it can.

## Seeds

| purpose | seeds | what it licenses |
|---|---|---|
| screening one change | 3 | "worth two more seeds" or "no sign of an effect". Never a default, never a claim. |
| deciding a gate | 5 | go or no-go to the next stage. |
| a number in the write-up | 10 | a finding. A gate that passes at five gets five more before its number is quoted. |

Seeds are `0 … n−1`, the same across every condition in a comparison, so differences are paired.

Why these numbers: Agarwal et al. 2021 find percentile bootstrap intervals good "for as few as N=10
runs" and report that "with 3 runs, bootstrap CIs underestimate the true 95% CIs". Five is not
reported. Their figures pool runs across many tasks and this project has one task, so ten is a
floor.

## The statistic

- **Interquartile mean** over seeds (`_stats.iqm`): the mean of the middle half.
- **95% percentile bootstrap interval** over seeds (`_stats.boot_ci`, 10,000 resamples, fixed
  seed so the same runs give the same interval).
- A training-log field is read over a **window** of updates (`_stats.window`): the last fifth
  unless stated. Never a single row.
- A difference between two conditions is the per-seed difference, then the same statistic and
  interval. Unpaired differences are labelled as such and get no interval.

## What a sentence must look like

- A gate: *"X exceeds control Y; the interval of the difference excludes zero (IQM d, 95% [a, b],
  n seeds)."* Never a bare number, never "improved".
- One seed: the words **single seed** appear beside the number wherever it is written — in a table,
  a commit message, a document. Two seeds: the mean and "no interval".
- A comparison whose interval includes zero supports no claim in either direction. Say "not
  separated at n seeds".

## Fields that must not be read at face value

| field | why | read instead |
|---|---|---|
| `entropy`, `entropy_coef` | a mean over all brains with absent brains as zero; tracks how many are alive | `entropy_live`, `probe.entropy`, `entropy_coef_live` |
| `watched_fraction` | counted over every slot and step, empty ones included | `watched_fraction_live` |
| `mean_age_at_death` | averages only agents who died in the window | share alive at a fixed day, or agent-years over a fixed horizon, in evaluation rollouts |
| `value.explained_variance`, `value.unshaped_ev` | both are circular: the critic's target contains the critic's own output. An untrained critic reads (about 0, high); one that learned only the shaping term reads (high, about 0) | the pair, to tell those two states apart; `value.death_auc_gain` to judge the critic, over a window of rows and with its `dying_steps` stated |
| drink-when-thirsty minus drink-when-full | the untrained network already shows +0.022 because "full" ticks include many with no water in reach | the same difference minus the untrained network's, or `probe.thirst_dP` |

The replacements exist in runs made after code version `4ef6d624ec27`. For older runs, divide the
first two rows by the share of slots alive before comparing runs, and say that you did.

## Controls every survival claim is set against

Random actions, the untrained network, and the scripted reflex (`reflex_cold`), on the same seeds
and the same world. "Better than untrained" is the minimum; "better than the reflex" is the gate.

## Run identity

A run folder belongs to one command. The harness refuses to resume a run under different arguments
(T-02), and every started run is appended to `<root>/registry.jsonl`. A number with no run folder
behind it is not a result.
