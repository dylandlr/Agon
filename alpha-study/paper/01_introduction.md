# 1 Introduction

Agon asks whether social behavior can emerge from survival pressure alone. Its simulated people are
rewarded for staying alive and nothing else: nothing pays for sharing, company or restraint, no
language model sits in the decision loop, and no human knowledge is built in. Whatever cooperation
appears must be learned because it helps the agents live. Agon: Eos is the simulator and training
code that carries out this program (Section 3).

A world like this quickly becomes a social dilemma. Water and food are scarce in places, other agents
are competitors as well as possible allies, and an agent can strike another. Our first selfish
learners did what learners in such worlds often do (Leibo et al., 2017; Perolat et al., 2017): a few
held the water while the rest never learned to drink, and once they shared one policy they fought
at the water instead.
The simplest lever on this is the reward itself. If each agent is paid partly for the group's
fortunes, conflict should cost it something, and helping should pay.

So how much of the group's reward should an agent receive? More is not necessarily better. A larger share
aligns each agent's incentive with the group's, which should reduce conflict. But it also dilutes
the agent's own learning signal: when an agent's reward is mostly the group's mean, its own good and
bad choices explain less of what it receives, and individual skills become harder to learn. Either
"more sharing is better" or an interior optimum is plausible, and which one holds is an empirical
question. In ethical terms, α runs from egoism (α = 0) to average utilitarianism (α = 1), where every
agent maximizes the group's mean welfare; our question is which of these a learner can actually act on.

**Central question.** In multi-agent reinforcement learning, how does α, the weight each agent
places on the group's mean reward instead of its own, change inter-agent violence, cooperation and
group survival?

We answer it in a reduced version of the Agon world with 8 agents, using decentralized PPO learners
that share one policy by averaging their weights after every update. Sharing changes how the
agents learn, not what they are rewarded for: at α = 0 they remain selfish. α is the only social
term in the reward.

**Findings in brief.** Any group reward (α ≥ 0.25) sharply reduces inter-agent violence and multiplies
survival by three to six times over selfish agents. Survival peaks at intermediate α (0.5–0.75) and
falls at α = 1, where agents die of thirst. Doubling the training narrows the drop at α = 1 but
does not close it.

**Contributions.**
1. A dose-response study of reward sharing: α ∈ {0, 0.25, 0.5, 0.75, 1}, three seeds each,
   evaluated on held-out worlds, with the rules for reading the results committed before the runs.
2. Reference points on both sides: random and scripted policies, a lone learner, and a condition
   with friendly fire off, which measures how much survival conflict costs.
3. A training-length check on the two contested α values, which separates slower learning from a
   lasting cost of full sharing.
4. The development path that made the comparison possible: the learner was fixed, and the cost of
   conflict measured, before the reward was varied.

Section 2 places this work in the literature. Sections 3 and 4 describe the world, the problem and
our methods, and Section 5 the results. Section 6 summarizes exploratory work on the full Agon world,
Section 7 discusses strengths and limitations, and Section 8 concludes.
