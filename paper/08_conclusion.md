# 8 Conclusion and Future Work

We asked how the weight an agent places on the group's reward changes violence, cooperation and
survival among learning agents in a survival world. A little group reward goes a long way: at
α = 0.25 inter-agent violence falls sharply and survival more than triples, and by α = 0.5 violence
causes 5% of deaths. Survival peaks at intermediate α (0.5–0.75). Full sharing (α = 1) ends the violence
too, but its agents fail at individual upkeep, and twice the training narrows that cost without
removing it. For learners like ours, the best reward is not the most selfless one: an agent needs
enough of its own reward to learn to look after itself, and enough of the group's to stop fighting.

Future work follows from the limitations:

- **A centralized critic at α = 1** (Yu et al., 2022), and possibly a counterfactual advantage
  (Foerster et al., 2018), to test whether the α = 1 cost is a credit-assignment problem a better
  learner can remove.
- **The full experiment in the full world:** α crossed with food abundance over three seeds, once
  bands persist across generations (Section 6.1).
- **Mixed populations,** with different α values in one band (McKee et al., 2020), and evaluation
  against partners the agents did not train with (Leibo et al., 2021).
- **Social learning,** which model-free agents do not do by default (Ndousse et al., 2021), as a
  route to cooperation that does not depend on the reward.
