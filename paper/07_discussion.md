# 7 Discussion

## 7.1 Interpreting the results

The answer to our question has two parts. Any group reward changes behavior sharply, and most of the
change has happened by α = 0.25: agents kill each other far less, stay together, huddle and deter
predators, and survive three to six times longer. Beyond that point, more sharing does not help, and
full sharing hurts. The cost at α = 1 shows up as a failure of individual upkeep (thirst), not as a
return of conflict.

We read the α = 1 result as a credit-assignment cost (Section 5.4): when an agent's own reward
carries only one eighth of the weight it learns from, its own choices explain little of what it
receives. This fits three observations: the cost falls on drinking, a behavior that benefits mostly
the drinker; it shrinks with more training; and the critic's explained variance is low at α = 1.
It is a reading, not a tested mechanism. A centralized critic or a counterfactual advantage
(Foerster et al., 2018) would test it directly.

The result also has an ethical reading. α = 1 is average utilitarianism: every agent maximizes the
group's mean welfare. Agents trained on that objective did worse by that same objective (global
reward 0.14 at α = 1 against 0.61 at α = 0.5) than agents that kept some self-interest. This is a
result about what a learner can learn from a reward, not about which reward is right: a better
learner might close the gap.

## 7.2 Strengths

- **One question, cleanly varied.** α is the only social term in the reward, and every run in the
  sweep shares the same code, world, learner and settings.
- **Reference points on both sides:** random and scripted policies below, a lone learner and friendly
  fire off above, so every number can be placed.
- **Held-out evaluation** on 32 worlds never seen in training.
- **Rules written before results.** The seed-gap rule and the questions for each batch of runs were
  committed before any of their results existed, and one claim (that α = 1 merely learns slower) was
  revised when the data required it.
- **A diagnosed baseline.** We fixed the learner and measured the cost of conflict before varying
  the reward, so the α effects are not confounded with a learning failure.

## 7.3 Limitations

- **A reduced world.** There is no reproduction, one map size and one food level, and a fixed
  population of 8. The full Agon world (Section 6) may behave differently.
- **Three seeds.** Our rule is conservative but not a significance test; α = 0.5 and 0.75 cannot be
  separated, and some claims rest on gaps only slightly larger than a seed range (α = 0.75 vs 1).
  The α = 0 condition mixes one run from an earlier experiment with two new ones, all with the same
  code and settings. In our setup the same seed did not reproduce a run exactly (the cause is untested), so
  seeds are samples, not replays.
- **Training length.** 10M agent-steps is not fully converged for every α; only α = 0.5 and 1 were
  extended to 20M, and both were close to a plateau, so a much longer run could still change the
  gap.
- **The learner.** Weight averaging approximates parameter sharing, and our critics are local. We
  did not test a centralized critic, the most direct remedy for the α = 1 cost.
- **Same partners at test time.** Each population is evaluated with the partners it trained with;
  we test new worlds, not new partners (Leibo et al., 2021).
- **Coarse cooperation measures.** Huddling, company and deterrence rise with peace as much as with
  α, and the one strongly cooperative act, joint hunting, never appeared.
- **The group mean includes the agent.** At α = 1 an agent's own reward still carries one eighth of
  the weight. An "others only" mean would make α = 1 fully selfless, and might behave differently.

## 7.4 Relation to the proposal

The proposal asked how the weight on group reward changes cooperation, group survival and collective
strategy, and hypothesized that selfish agents would form a surviving set that social reward would
enlarge. The second part held at every α > 0. The first did not hold as stated: selfish agents left
only a few survivors, in a minority of worlds. We delivered the promised α comparison, extended from
three values to five, on three seeds. We changed the order of work when the first baseline failed:
the learner was fixed first, the world was reduced to the smallest setting that poses the question,
and scarce food, a larger map, a centralized critic and social learning moved to future work.
Reproduction and the full world continue in the exploratory work of Section 6.
