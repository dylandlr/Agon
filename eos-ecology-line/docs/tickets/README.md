# Tickets

The work that turns [`../REVIEW.md`](../REVIEW.md)'s findings into [`../DESIGN.md`](../DESIGN.md).
Do them in order within a stage. A gate (T-12, T-13, T-18) must pass before anything after it
starts; if it fails, the work is to find out why at that stage.

```mermaid
flowchart TB
  subgraph F["Foundation — results you can trust"]
    T01[T-01 research presets] --> T04[T-04 need-dependence probe]
    T01 --> T05[T-05 preflight]
    T02[T-02 run identity]
    T03[T-03 ablation table + protocol]
    T06[T-06 fast tests, log, docs]
  end
  subgraph G0s["G0 — the learner works  (hours, local GPU)"]
    T04 --> T27[T-27 critic check]
    T27 --> T08 & T09
    T07[T-07 copying neighbours] --> T09[T-09 critic]
    T08[T-08 world model] --> T09
    T07 --> T10[T-10 sleep, retention, entropy]
    T08 --> T10
    T09 --> T11[T-11 hazard head]
    T10 --> T12{{T-12 GATE G0}}
    T11 --> T12
    T12 -. pass or fail .-> T26A[T-26 step A: shared brain, test bed]
  end
  subgraph G1s["G1 — individuals survive"]
    T13{{T-13 GATE G1}} --> T14[T-14 course experiment]
    T13 --> T15[T-15 horizon]
    T13 -. if step A separates .-> T26B[T-26 step B: shared brain at G1 scale]
  end
  subgraph G2s["G2 — the band persists"]
    T16[T-16 inheritance] --> T18{{T-18 GATE G2}}
    T17[T-17 kin reward: your call] --> T18
    T18 -. fails on infants .-> T19[T-19 mixed-age founders]
  end
  subgraph G3s["G3 — society measured"]
    T20[T-20 watching rebuilt] --> T21[T-21 G3 report]
  end
  T04 --> T07 & T08
  T02 --> T07 & T08
  T05 --> T13
  T12 --> T13
  T13 --> T16
  T18 --> T20
  subgraph D["Debt — not on the path"]
    T22[T-22 empty slots]
    T23[T-23 1-minute learner]
    T24[T-24 split step]
    T25[T-25 unused genes]
  end
```

| # | ticket | stage | fixes | size | needs a GPU |
|---|---|---|---|---|---|
| [T-01](T-01-research-presets.md) | **done** — Research presets; the wrong tick length is refused | foundation | O-4, E-2, L-4, C-1 | S | no |
| [T-02](T-02-run-identity.md) | **done** — A run resumes only under the command that started it | foundation | C-7 | S | no |
| [T-03](T-03-evidence-tooling.md) | **tooling done; November table open** — Runs → table with intervals | foundation | E-1, E-3 | M | no (needs the Drive files) |
| [T-04](T-04-need-dependence-probe.md) | **done** — Every log says whether behaviour depends on need; entropy and critic fit that can be trusted | foundation | D-11, L-9, L-15 | M | no |
| [T-05](T-05-preflight.md) | **done** (RTX 5070: 8 worlds, 4,009 slot-steps/s; 16 out of memory) — Know whether a run fits and how long it takes | foundation | C-3, C-8 | S | to fill the table |
| [T-06](T-06-hygiene.md) | **log and fast tier done (300 tests, 35 s, 2026-11-30); CI and README opening open** — Fast tests, append-only log, docs that match | foundation | C-5, C-6, E-5 | S | no |
| [T-07](T-07-imitation.md) | What copying and the retention loss each do; copying off for stage 1 | G0 | L-1, L-9, E-4, E-6 | M | yes |
| [T-08](T-08-world-model.md) | What the world model does to the brain, measured; imagination skipped | G0 | L-2, L-10, C-2 | M | yes |
| [T-09](T-09-critic.md) | Standard equipment for the critic, judged on death ranking (T-27) | G0 | L-5, L-6, L-15 | M | yes |
| [T-10](T-10-sleep-retention-entropy.md) | Cost of sleep-weighting; an entropy floor that is a floor | G0 | L-9, L-16 | S | yes |
| [T-11](T-11-hazard-head.md) | The hazard head, on the right config | G0 | L-11 | S | yes |
| [T-12](T-12-g0-gate.md) | **Gate G0** | G0 | — | S | yes |
| [T-13](T-13-g1-gate.md) | **Gate G1** — RQ1 | G1 | O-3, E-7 | M | yes, ~24 A100-h, as much again before write-up |
| [T-14](T-14-core-experiment.md) | The course experiment — RQC | after G1 | — | M | yes |
| [T-15](T-15-horizon.md) | Does a longer horizon buy winter behaviour | after G1 | O-1 | S | yes |
| [T-16](T-16-inheritance.md) | Generations only where an individual is one individual | G2 | L-7, L-8 | M | no |
| [T-17](T-17-kin-reward.md) | Relatives one cannot see — **your decision** | G2 | O-2 | S | optional |
| [T-18](T-18-g2-gate.md) | **Gate G2** — RQ2 | G2 | O-3 | M | yes |
| [T-19](T-19-mixed-age-founders.md) | (if G2 fails on infants) mixed-age founders | G2 | D-3 gap | M | yes |
| [T-20](T-20-watching-rebuilt.md) | Watching rebuilt so hidden means hidden | G3 | L-1 | M | yes |
| [T-21](T-21-g3-measures.md) | **G3 report** — RQ3 | G3 | E-1 | L | yes |
| [T-22](T-22-empty-slots.md) | Skip brains for empty slots | debt | C-1, C-2 | M | no |
| [T-23](T-23-fine-ticks.md) | Learner at 1-minute ticks | debt | L-3 | M | yes |
| [T-24](T-24-split-step.md) | Split the 1,700-line step | debt | C-4 | L | no |
| [T-25](T-25-unused-genes.md) | Every gene does something or goes | debt | O-5 | S | no |
| [T-27](T-27-critic-check.md) | **done** — A check on the critic that the critic did not write | G0 | L-15, L-17 | S | no |
| [T-26](T-26-shared-brain.md) | A shared brain beside own brains — **test bed, your answer of 2026-11-28** | G0 and G1 | L-4 | S + runs | yes |
| [T-28](T-28-sleep-stages-and-rem.md) | Sleep stages, and a loop that runs during them — **a feature request for later; nothing starts until G0 says the sleep learning that exists does anything** | backlog | none yet | L + runs | yes |

## The first experiment to run

[`../G0_SCREEN.md`](../G0_SCREEN.md): the arms of T-07, T-08, T-10, T-11 and T-26 that today's flags
can express, merged into one experiment against one shared baseline, with the untrained reference
T-12 needs. `python scripts/experiment.py g0 --root <folder>`. The arms that need new learner code
are the second screen, built once this one has said where to look.

## What each ticket contains

**Why** (the finding and its evidence), **Outcome**, **Steps** (files, functions, flags), **Tests**,
**Done when** (a check someone else can run), and where it matters **If it goes wrong**.

## Rules that apply to all of them

- One change per comparison. Every G0 ticket varies one thing against the same seeds.
- A ticket that changes `lifesim/*.py`, `train_phase2.py` or `continuous_world.py` changes
  `code_version`. Never land one in the middle of a gate run; say in the commit which runs it
  invalidates.
- A number from one seed is written as "single seed" wherever it appears.
- A prediction is written down before the run, and the result is recorded whichever way it comes
  out.
- Nothing is committed without its tests having run, and the commit says so if any were pending.
