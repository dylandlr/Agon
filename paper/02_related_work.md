# 2 Related Work

Our work draws on two lines of research: multi-agent reinforcement learning (MARL) in social
dilemmas, and the trade-offs between independent, shared and centralized learners. Our approach was
also informed throughout by the course text (Sutton & Barto, 2018), in particular its treatment of
policy-gradient and actor-critic methods, function approximation and partial observability.

## 2.1 Social dilemmas and conflict

Leibo et al. (2017) define a sequential social dilemma as a Markov game in which cooperation and
defection are properties of whole policies rather than single actions. Their independent deep
Q-learners collect apples and can tag rivals out of the game, and they tag more as apples grow scarce.
Perolat et al. (2017) study a common-pool resource with the same kind of learners and find that the
first agent to learn exclusion can monopolize the resource for a long time. This is the closest
published account of our first baseline, in which a few networks held the water and the rest never
learned to drink. Our setting differs in the stakes: exclusion in their games is temporary, while
ours is lethal, and with friendly fire off our agents live about six times longer. Neural MMO
(Suarez et al., 2019) is the closest existing environment, with food, water, combat and a reward of
one per tick alive; its question is how population size shapes competence, ours how reward mixing
shapes cooperation at a fixed size. Melting Pot (Leibo et al., 2021) argues that co-players are part
of the environment and should be varied at test time. Our held-out worlds vary the physical
conditions but not the partners, which limits what our results show.

## 2.2 Reward sharing and social preferences

Peysakhovich and Lerer (2018) give each agent the utility (1 − α)·R_i + α·R_j and show that
prosociality helps agents reach the cooperative equilibrium in Stag Hunt games. Our reward is the
same blend, generalized from one partner to the mean of eight, swept up to α = 1, and applied in a
survival world with lethal conflict rather than a coordination game. They also warn that prosocial
rewards raise the variance of what each agent observes, which can slow learning. Our critics agree:
their explained variance falls from 0.21–0.29 at α = 0 to 0.06–0.19 at α = 1, although it is
similarly low with friendly fire off (0.11–0.16), so shared reward is not the only cause. McKee et al.
(2020) mix an agent's reward with the others' through a social value orientation and find that
uniformly altruistic populations earn high collective return but show "lazy" agents; this is the
nearest published analogue of our α = 1 agents that fail to drink. Hughes et al. (2018) penalize
inequity instead, and Jaques et al. (2019) reward influence over other agents' actions. Our α is the
simplest member of this family: a linear mix with no model of the others.

## 2.3 Independent, shared and centralized learners

All our experiments use PPO (Schulman et al., 2017) with generalized advantage estimation
(Schulman et al., 2016), unmodified. De Witt et al. (2020) show that independent PPO, with critics
that see only local observations, matches centralized methods on hard cooperative benchmarks, and
Yu et al. (2022) show that MAPPO, which adds a centralized critic, is strong on the same kind of tasks. Both share parameters across
agents. Gupta et al. (2017) found parameter sharing the most scalable training scheme in
cooperative control, and our results agree on learning: with sharing, every agent learned to drink.
They disagree on outcome, for a reason cooperative tasks cannot reveal. With selfish rewards,
sharing spread the competence to kill along with the competence to drink. Our sharing is federated
averaging (McMahan et al., 2017) applied to agents after every update; we use it outside the
cooperative setting where IPPO and parameter sharing were validated.

## 2.4 Credit assignment under team reward

Sunehag et al. (2018) name two failure modes of learning from a team reward: a "lazy" agent whose
exploration would lower the team's return, and spurious reward signals that come from teammates'
behaviour the agent cannot observe. Our α = 1 runs are the second case: local critics trained on a
group mean. Foerster et al. (2018) address it for actor-critic methods with a centralized critic and a
counterfactual advantage that isolates each agent's contribution. We did not implement either; they
frame our reading of the α = 1 result (Section 5.4) and the centralized critic we propose as the
next step (Section 8).
