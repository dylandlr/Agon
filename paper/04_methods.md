# 4 Methods

## 4.1 Learner

Each agent is controlled by a recurrent actor-critic: an MLP encoder of the observation, a GRU with
128 hidden units, and separate policy and value heads. We train it with PPO (Schulman et al., 2017)
using generalized advantage estimation (Schulman et al., 2016; λ = 0.95). Each agent's critic sees
only that agent's observation, so this is independent PPO (IPPO; de Witt et al., 2020) rather than
MAPPO (Yu et al., 2022), which would add a centralized critic. The training loop follows the
structure of PureJaxRL (Lu et al., 2022): eight replica worlds run in parallel, each update collects
128 ticks from every world (8,192 agent-steps), and each agent then takes 16 Adam steps on its own
experience (4 epochs of 4 minibatches).

**Approximate parameter sharing.** Our first baseline gave every agent its own network (Section 5.1).
Most of those networks never learned to drink, so in every later experiment, after each update, we
average all eight agents' weights and Adam moments. The agents still act on their own observations
and learn from their own rewards, but they end each update with one shared policy. This is
federated averaging (McMahan et al., 2017) applied after every update, close to full parameter
sharing (Gupta et al., 2017): before averaging, a weight differed from the agents' mean by
0.00024 or less on average, in every run. It does not change what each agent is rewarded for, so at α = 0 the
agents remain selfish learners that happen to share a policy.

## 4.2 Training

Each run trains for 10M agent-steps (1,220 updates, about 1.25M ticks per agent across the replica
worlds) on one GTX 1660 Ti laptop GPU, about 1 h 15 min per run. The learning rate is constant
(3 × 10⁻⁴), so a run can be stopped and resumed exactly where it left off. For the training-length
check we resumed the 10M checkpoints of α = 0.5 and α = 1 for another 10M; with no schedule to
restart, this is the same as one 20M run. Every condition was run with 3 seeds. Appendix A lists every
parameter and how its value was chosen; most are the simulator's defaults, and we changed one only
when a diagnostic or the hardware gave us a reason.

**Why 10M.** Our first baselines plateaued early: the independent learners by about 4M agent-steps,
and a single agent alone got most of its gain by 3M. Extending the first shared-policy run from 10M
to 20M changed nothing. Ten million agent-steps also fit the compute we had, about 1 h 15 min per run,
so a night could hold a full set of seeds. We then checked the choice directly: two α values were
extended to 20M (below). That check showed that 10M had not fully converged for every α, but it had
learned enough for the comparison: from 10M to 20M, the ordering of the two α values and the near
absence of violence stayed the same, while the gap between them narrowed (Section 5.6).

**The final design.** Every claim in Section 5 rests on the following runs, all with the same
code, world, learner and settings, differing only in α and the seed:

- **The α sweep:** α ∈ {0, 0.25, 0.5, 0.75, 1}, seeds 0, 1 and 2 for each, 10M agent-steps per run:
  15 runs. The α = 0 run with seed 1 is the second shared-policy baseline, and the α = 1 runs with
  seeds 0 and 1 are those of our first group-reward experiment; both were made with the same code
  and settings as the rest of the sweep, so we reuse them rather than retrain them.
- **The training-length check:** the six α = 0.5 and α = 1 runs, each resumed from 10M to 20M.
- **References:** friendly fire off (α = 0, 2 seeds, 10M), one learner alone (1 seed, 10M) and the
  independent learners of our first baseline (3 seeds, 20M), plus the random and scripted policies.

In all, the sweep and the check took about 210M agent-steps, roughly 26 GPU-hours.

## 4.3 Evaluation

All results come from **32 held-out worlds** (seed 12345) that no policy saw in training, one year
each, with actions sampled from the policy. Our main survival measure is **living ticks per
death**: all ticks lived by all agents divided by the number of deaths. Unlike mean age at death, it
counts survivors' time and does not reward a policy for having few, early deaths. We also report the
share of worlds with a survivor at year end, the global reward per world-day, strikes on other agents
per 1,000 agent-ticks, causes of death, and the cooperation counts the world records: predators
deterred by a neighbour, winter huddling, time in company, gifts and large prey killed. Greedy play
(always the most likely action) was far worse than sampling in every condition, so we report sampled
play throughout.

**Inter-agent violence.** An agent can strike any agent in an adjacent cell. A strike that lands
does damage (none with friendly fire off), and an agent whose death follows from that damage
counts as a **death by violence**, one of the world's recorded causes of death alongside thirst,
starvation, cold, disease, predation, falls and injury. We measure violence two ways: how often
agents strike each other (strikes that land on another agent, per 1,000 agent-ticks) and what
share of all deaths are by violence. The first measures conflict, the second its cost.

## 4.4 Reference policies

- **Random:** a uniformly random valid action each tick. The floor (190 living ticks per death).
- **Scripted forager:** sees the whole map and follows fixed priorities (flee, drink, eat, rest,
  shelter). It never cooperates and is not optimal; it is a reference point (1,171).
- **One learner alone:** the same learner with one agent per world (1,433). It shows what an agent
  can do with no one to fight or help.
- **Friendly fire off:** shared policy, α = 0, but strikes on other agents do no damage (2,275). It
  shows what survival looks like once conflict is removed by the world rather than by the reward.

## 4.5 Statistics

With three seeds per condition, a significance test would mean little, so we show every seed and
use one simple, conservative rule: **two conditions differ only if their seed means differ by more
than the larger of their two seed ranges.** The range (highest seed minus lowest) is how far a
result moves by chance when only the seed changes, so a difference must be larger than that to
count. For example, α = 0.5 and α = 0.75 differ by 281 in mean survival, but α = 0.75's seeds alone
span 468, so we do not separate them. This is not a significance test, and we do not call its
results significant. For each batch of runs we wrote this rule, and the questions the batch would
answer, into the experiment's log and committed it before seeing any of its results. Where a later
batch could have overturned an earlier claim, we said in advance that the claim would be dropped.