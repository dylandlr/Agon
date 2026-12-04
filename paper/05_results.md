# 5 Results

All numbers are from the 32 held-out worlds with sampled actions (Section 4.3). Where we give one
number for a condition it is the mean over seeds; the seeds themselves are in the figures and in
Tables A–C.

## 5.1 Fixing the learner

Our first baseline gave each of the 8 agents its own network, with selfish reward (α = 0), for
20M agent-steps on 3 seeds. Survival rose from random's level in the first ~4M steps and then stalled
at 294, 442 and 385 living ticks per death, far below the scripted forager (1,171). Survival was a
lagging indicator of a learning failure. The same learner alone in the world reached 1,433, so the
world was survivable; the problem was the other agents. Looking agent by agent, a few networks
learned to hold the water camp and lived long (up to ~940 living ticks per death), while the rest
never learned to drink reliably (as low as 161). Independent learners locked in early winners, and
the losers stopped producing useful experience.

We therefore averaged the agents' weights after every update (Section 4.1). This fixed the learning
failure: every agent learned to drink (81 drinks per life against 43–55), thirst deaths fell by two
thirds and survival evened out across individuals. It did not fix survival. With one shared selfish
policy, agents now met at the water and fought there: violence rose to 52–60% of all deaths, and
survival stayed in the first baseline's range (386 and 319; Table B). Training to 20M changed
nothing.

## 5.2 Turning off friendly fire

To find out whether violence was what capped survival, we kept everything the same (shared policy,
selfish reward, same world) and made strikes on other agents harmless. Agents could still strike;
the strikes did no damage. Survival jumped about sixfold, to 2,219 and 2,331 living ticks per death,
with a survivor in 59% of worlds. This is well above the lone agent (1,433): once agents cannot hurt
each other, living in a group pays, through huddling for warmth and predators that avoid agents with
neighbours. So conflict, not the learner or the world, was the limit. Friendly fire off is not a
solution, since it changes the world rather than the agents, but it gives a ceiling for what peace
is worth here: about 2,275 living ticks per death. The question for the rest of this section is how
much of that gap a reward can close when strikes still do damage.

## 5.3 Violence falls with α

Even a small group weight nearly ends the fighting (Figure 2). Strikes landing on other agents fall
from 17.5 per 1,000 agent-ticks at α = 0 to 3.3 at α = 0.25, 1.0 at α = 0.5 and 0.3 at α = 0.75 and 1.
Deaths by violence fall from 57% of all deaths to 17%, 5%, and under 1%. Most of the drop has
happened by α = 0.25, and violence is essentially gone by α = 0.75. The seeds agree closely on this:
every α > 0 seed strikes less than every α = 0 seed.

<!-- Figure 2: fig2_violence_by_alpha.png -->

## 5.4 Survival peaks at intermediate α

Every α > 0 run outlives every α = 0 run, by at least 2.3× (Figure 1). Mean living ticks per death
are 310 at α = 0, 1,105 at α = 0.25, **1,735 at α = 0.5**, 1,454 at α = 0.75 and 956 at α = 1.
Survival does not keep rising with α; it peaks in the middle. Worlds with a survivor at year end
(20%, 43%, 52%, 47%, 24%) and global reward per world-day (−0.66, 0.25, 0.61, 0.49, 0.14) follow the
same shape. At α = 0.5 the agents outlive a lone learner (1,433) and α = 0.75 matches it; the best
α = 0.5 seed (1,930) is about 15% below the friendly-fire-off ceiling (2,275).

By the seed-gap rule (Section 4.5):

| Comparison | Difference of means | Larger seed range | Distinguished? |
| --- | --- | --- | --- |
| Every α > 0 vs α = 0 | 646 or more | 482 | Yes |
| α = 0.5 vs α = 0.25 | 630 | 386 | Yes |
| α = 0.5 vs α = 1 | 779 | 482 | Yes |
| α = 0.75 vs α = 1 | 498 | 482 | Narrowly |
| α = 0.5 vs α = 0.75 | 281 | 468 | No |
| α = 0.75 vs α = 0.25 | 349 | 468 | No |
| α = 0.25 vs α = 1 | 149 | 482 | No |

So the supported claims are: any group reward beats none; α = 0.5 beats both α = 0.25 and α = 1; and
the best region is α = 0.5–0.75, which we cannot separate.

<!-- Figure 1: fig1_survival_by_alpha.png -->

## 5.5 What kills agents at each α

If α = 1 ends the violence, why does it survive worse than α = 0.5? The causes of death answer this
(Figure 4). As α rises, violence gives way to the ordinary hazards of the world, cold, starvation and
disease, which is what we would expect once agents stop killing each other. But thirst follows a
U-shape: 16% of deaths at α = 0, 6–8% at α = 0.25 and 0.5, 19% at α = 0.75, and **42% at α = 1**. At
full sharing, agents die of the most basic failure in the world: not drinking.

We read this as a credit-assignment cost. Drinking benefits mainly the agent that drinks. At α = 1
its own reward carries only 1/8 of the weight in what it learns from (Section 3.4); the rest is the
group's mean, which also moves with seven other agents' fortunes. The signal that says "you drank,
and that was good" is diluted and noisy, so the habit is learned more slowly. At α = 0.5 the
agent's own reward still carries more than half the weight, which is enough to learn individual
upkeep and still enough group weight to stop fighting. We did not test this reading directly, but
the training-length check below is consistent with it.

<!-- Figure 4: fig4_causes_by_alpha.png -->

## 5.6 Cooperation

The cooperative behaviours the world records rise with any α > 0, but mostly together with peace
rather than in proportion to α (Table A). Time in company rises from 47% at α = 0 to 93–98%; winter
huddling from none to 72–90%; predators deterred by a neighbour from 0.36 to 1.05–1.28 per 1,000
agent-ticks (random play: 0.80). All three jump at α = 0.25 and change little after. Gifts vary more
between seeds than between α values. Two cautions apply. First, selfish agents with friendly fire
off also huddle (87–88%) and give gifts, so these behaviours follow from agents living together
without killing each other, not specifically from group reward. Second, the hardest cooperative act
the world offers, hunting large prey that needs two hunters striking together, never appears at
any α > 0, and is rare even at α = 0 (about 3 large prey per evaluation). The
cooperation we found is mostly staying together, and its benefits come from the world's physics.

## 5.7 Training length

Two of three α = 1 runs were still improving at 10M (Figure 3, left), so the drop at α = 1 might only
mean it learns more slowly. We resumed all three α = 1 runs and, for a fair comparison, all three
α = 0.5 runs, to 20M (Table C; Figure 3, right). Both improved: α = 1 from 956 to **1,270** living
ticks per death (thirst deaths 42% → 19%), and α = 0.5 from 1,735 to **1,955**. No α = 1 run reached
α = 0.5's 20M range (1,740–2,157), and by the seed-gap rule α = 0.5 is still above α = 1 at 20M
(difference 685, larger range 609). The drop at α = 1 is therefore partly slower learning, with the
thirst deaths falling as the extra training helps, and partly a cost that twice the training does
not remove. Both α values were close to a plateau in the last few million steps, so we cannot rule
out that much longer training would close the gap.

<!-- Figure 3: fig3_training.png -->
<!-- Tables A (sweep), B (development path) and C (20M) from tables.md; Table A probably trimmed to
the main rows in the paper, full version in the appendix. -->
