# Agon and Agon: Eos, a summary for a new collaborator

**Project files:** https://github.com/dylandlr/agon/tree/needs-arena (the `needs-arena` branch holds the current code; start with `README.md`, then `VALIDATION.md`)

## What Agon is

Agon is a research project that asks one question: if simulated people are rewarded only for staying alive and for their relatives staying alive, do social behaviours appear on their own? That covers cooperation, pair bonds, child care, sharing, hierarchy and culture.

Nothing human is given to the agents. No language model sits in the decision loop, because it would bring in human knowledge about fire, kinship and law, and that is exactly what the project wants to see appear or fail to appear. Every interesting behaviour is made possible by the physics of the world and is never rewarded directly.

## What Agon: Eos is

Agon: Eos is the simulator and training code that carries out the project. The Python package is called `lifesim`. It is the course project for CSCE 642 at Texas A&M.

- **World.** A grid map with grass, forest, rock, water, caves, seasons, weather, plants that regrow, prey, and predators. It is written in JAX, so thousands of ticks run per second on a GPU.
- **Bodies.** Each agent has hunger, thirst, energy, health, body temperature, injury, disease, stress, and ageing. Traits are inherited with mutation.
- **Senses and actions.** Agents see an 11 x 11 patch around them, never the whole map. They choose among about 75 actions: move, gather, eat, drink, strike, give, touch, signal, mate, rest, and a few given survival skills such as forage, flee, and seek shelter.
- **Learning.** Recurrent PPO (a GRU actor-critic in Flax), one policy per individual with a shared trunk.
- **Reward.** Change in felt well-being (food, water, warmth, health) plus a term for living relatives. Nothing pays for hunting, sharing, fire, speech, or company.
- **Reproduction.** Two agents must both choose to mate within a short window. Pregnancy, birth, nursing, and a helpless infancy follow. Children inherit genes from both parents.
- **Tools around it.** An event recorder with exact rewind, a browser playback page, cause-and-effect stories for each life, and analyses of society, hierarchy, and culture.

## How we test it

1. **Mechanical checks.** `VALIDATION.md` lists 9 checks that each behaviour is possible and pays off (group hunting, fire, cooking, huddling, predator deterrence, learning by watching). All 9 pass. The unit tests pass too.
2. **Arena tests.** A small, fast world that isolates one decision, with scripted agents as baselines. We use it to find out why a behaviour is not learned before changing the full world.
3. **Full-world training** on the `society30` preset: 8 founders on a 32 x 32 map, half-hour ticks.
4. **Continuous world.** The trained band is placed in one world that is never reset. The goal is that children are born, grow up, and the population outlasts its founders.

## Where it stands (3 December 2026)

- **Survival is learned.** Trained agents forage, drink, flee predators, and live far longer than random agents.
- **Mating is learned, slowly.** In full-world training it rises from 0.5 to about 9 matings per 1,000 ticks by 14 million steps, then eases to 5 to 7.
- **The first births have happened in the continuous world.** After 20 million training steps, four bands (four seeds) had 7 conceptions and 5 births between them. Two bands were still alive at day 120.
- **No band has yet outlasted its founders.** That is the gate we still have to pass. All five children starved after their mother died, and every conception came in the first 13 days.
- **We found why, and it was the test.** From about day 10, nearly every mating failed because the woman was below 85% of her ideal weight, the world's rule for fertility. The test world had kept a training aid called need shocks, which drops each agent's food to a low level about once a day. Fat is lost eight times faster than it is regained, so women stayed too thin and nursing mothers starved. Need shocks are now off in the test world. On the first rerun, women's food rose from about 0.4 to about 0.8 and no mating was blocked for thinness. Across all four seeds rerun this way there were 6 conceptions and 4 births, spread over the whole run, and no mother starved while nursing. One child grew to adulthood and outlived every founder, which is a first. The other three died as infants, and no band lasted.
- **The desire drive is being repaired.** The first version gave an early burst of mating that then faded, and runs without it ended with five to eight times more mating. It faded because desire was only felt as shaping: the relief at mating equals what was lost while desire built, so a whole cycle pays nothing. The repair is a small real cost for each tick of unmet desire, which mating ends. It is off until an arena test shows mating that lasts.
- **Cold is the main killer in the full world.** In training, cold is the top cause of death, and agents barely seek shelter when chilled. In the cold arena, though, the learner did solve it on both seeds: it stays under cover almost all the time, had no deaths from cold, and outlived a scripted agent that seeks shelter when chilled. In the full world the same thing shows up unevenly: founders who survive winter live in the forest nearly all the time, and those who freeze stay in the open a few cells away. Cold killed 14 of 32 founders in the latest runs. Nobody reacts to feeling cold; living under cover is a habit that only some individuals have learned.

## What comes next

1. Check whether the forest-living habit spreads with more training (compare the 10M and 20M policies).
2. If it does not, test in the arena whether agents can learn to move to cover when a slow winter arrives, then fix and train longer.
3. Once children grow up and the band persists, run the core experiment: reward sharing (0, 0.5, 1) by food abundance (1.0, 0.4) by three seeds, comparing survival, cooperation, violence, hierarchy, and culture.

## How to run it

```bash
git clone -b needs-arena https://github.com/dylandlr/agon
cd agon
bash setup_local.sh                      # Windows without WSL: setup_local.ps1
python scripts/run_local.py --quick      # about 10 minutes on a CPU
```

A GPU needs NVIDIA on Linux, or Windows through WSL2. The `colab/` folder has a notebook for a Colab A100, and `hprc/` has the job scripts for the Texas A&M Grace cluster.

## Where to look first

| File | What it holds |
| --- | --- |
| `lifesim/env.py` | The world: reset, step, observe, action mask |
| `lifesim/config.py` | Every dial of the world and the reward |
| `lifesim/ppo_multi.py` | Multi-agent PPO training |
| `scripts/arena.py` | The small arena tests and scripted baselines |
| `scripts/experiment.py` | The validation and core experiments |
| `scripts/continuous_world.py` | The never-reset world test |
