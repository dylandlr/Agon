# 3 Environment and Problem Formulation

## 3.1 Agon: Eos

Agon: Eos is our simulator for the wider Agon question, written in JAX so that the world and the
learner compile together and run thousands of ticks per second on one GPU. The full world (Section 6)
has terrain, seasons, weather, regrowing plants, prey and predators, and bodies with hunger, thirst,
energy, health, temperature, injury, disease and stress. Agents see an 11 × 11 patch around
themselves (5 × 5 at night, except by firelight), never the whole map, and choose among 84 discrete actions: move,
gather, eat, drink, strike, give, touch, signal, rest and a few built-in skills such as foraging and
fleeing. Every behaviour of interest is made possible by the world's physics and none is rewarded
directly.

## 3.2 The minimal configuration

No multi-agent configuration of the full world had been shown to train when this project began, so
every experiment in this paper uses a reduced world: the smallest setting that still poses our
question. It is a 32 × 32 map of grass, forest, rock and water with day and night, seasons and
weather, and **8 agents** that start as a band near water. An episode is one compressed year (40
days of 48 ticks, 1,920 ticks), with winter in the last 10 days; a world restarts at year end or when
every agent has died. There is no reproduction, so the same 8 individuals live each episode.

We kept everything that can make another agent useful or dangerous: food, water and cold; disease;
falls and injury; small prey; large prey that only fall to two or more hunters striking in the same
tick; predators that will not attack an agent with a neighbour; huddling for warmth; fire; messages
that cost energy; touch; gifts (dropping food for another); and striking other agents, which does
damage. We turned off sleep, minerals, extra animal species, bees and termites, animal byproducts
and the later ecology layers, which add choices but not significant social structure.

## 3.3 The sequential decision problem

We model the world as a partially observable stochastic game. At tick *t* the state *s_t* holds the
map, every body, every animal and the weather. Each agent *i* receives a local observation
*o_t^i*: its 11 × 11 view (terrain, plants, animals, other agents and fire), its own body state and
the messages it heard, about 8,300 values in all. It chooses an action *a_t^i* from the 84, the world
applies all 8 actions at once with stochastic weather, animal movement and disease, and each living
agent receives a reward *r_t^i*. An agent's episode ends at its own death or at year end.

The problem is sequential in two senses. First, nearly every payoff is delayed: water is a walk
away, a store of food must be gathered before winter, and a strike now can lead to a death many
ticks later. With a discount of γ = 0.997 the effective horizon is about 330 ticks, roughly a week of
world time. Second, the agent sees only part of the state, so it must remember: where the water
was, who struck it, whether night or winter is coming. This is why the policy is recurrent (Section 4).
The other agents are learning at the same time, so from any one agent's view the environment is
non-stationary.

## 3.4 Reward and the group weight α

The base reward pays only for the agent's own survival: +0.01 per tick alive, −1 on death, plus
potential-based shaping on the agent's own felt well-being *W* (health, food, water, energy,
warmth and calm), γ·*W*(after) − *W*(before) (Ng et al., 1999). The shaping is dense but cannot be
farmed, because any loop of actions that returns to where it started earns about zero. Every channel
through which another agent's fortunes could reach this reward (empathy, kinship, envy, grief and
the like) is set to zero, so any cooperation must be learned because it helps the learner survive.
This is a deliberate difference from the full Agon world (Section 6), whose reward also values
living relatives: we wanted the only social term in the reward to be the one we vary.

That term is the group weight α. Each agent trains on

  *r'_i* = (1 − α) · *r_i* + α · (1/N) Σ_j *r_j*,

where the mean runs over all *N* = 8 agents **including i**. At α = 0 an agent is fully selfish; at
α = 1 every agent receives the group mean. Because the mean includes the agent itself, its own
reward still carries weight (1 − α) + α/8: 0.78, 0.56, 0.34 and 0.125 at α = 0.25, 0.5, 0.75 and
1/. An agent's return stops at its own death, so even at α = 1 a dead agent no longer collects the
group's reward. We test α ∈ {0, 0.25, 0.5, 0.75, 1}.

<!-- Figure slot (optional): one frame from the playback page showing the band, water and a
predator. To be captured if the playback tool still loads our checkpoints. -->
