# 6 Exploratory Work

<!-- SKELETON FOR DYLAN. Drafted by Claude from Dylan's two summaries (2026-12-03); every number
below is copied from them and still needs Dylan's check. Rewrite freely: this section is his.
Please keep (1) seed counts next to every result, (2) "preliminary" where runs are single or still
going, and (3) the distinction between his reward (well-being + kin) and ours (Section 3.4). -->

Alongside the α study, we explored three directions that bear on the wider Agon question. None is
part of the analytical core of this paper; we report them as preliminary.

## 6.1 The full Agon world

The full world adds what our minimal configuration turns off: reproduction, nursing and a helpless
infancy, traits inherited with mutation, and a richer ecology. Its reward also differs from ours: it
pays for changes in felt well-being plus a term for living relatives, where ours pays for the
agent's own survival only. Training uses the `society30` preset: 8 founders on a 32 × 32 map.

- **Validation.** Nine mechanical checks confirm that each target behavior is possible in the world
  and pays off when performed: group hunting, fire, cooking, huddling, predator deterrence and
  learning by watching, among others. All nine pass.
- **Survival and mating are learned.** Trained agents forage, drink and flee predators, and live far
  longer than random agents. Mating rises from about 0.5 to about 9 per 1,000 ticks by 14M training
  steps, then eases to 5–7. A reward for desire was tried and removed: it gave an early burst of
  mating that faded, and runs without it ended with five to eight times more mating.
- **First births in a continuous world.** A trained band is placed in a world that never resets.
  After 20M training steps, one band produced a birth and lasted about 90 days. Of three further
  seeds, one was alive at day 115 of 120 with at least two births, one died out by day 55 with none,
  and one was still running. <!-- Dylan: final status of the running seed? -->
- **The open gate.** No band has yet outlasted its founders. Cold is the main cause of death, and
  agents rarely seek shelter when chilled. In a small "cold arena", a scripted agent that seeks
  shelter when cold lives about six times longer than one that follows a fixed routine, which shows
  the gain available. <!-- Dylan: has the learned cold-arena result come in? -->

The core experiment planned for this world crosses reward sharing (α = 0, 0.5, 1) with food
abundance (normal and scarce) over three seeds. It waits on bands that persist across generations.

## 6.2 A colony game

<!-- Dylan: one short paragraph. Suggested content from the summary: a single-page browser game
on the same theme (12 biomes, bands of about 8 founders growing to about 24, rival bands); survival
runs on rules plus a learned personal layer; beliefs, words and technologies are learned and spread
socially; across 24 test worlds, survivors rose from 342 to 390 after the latest changes, with no
colony wiped out; starvation is the main killer. Worth one sentence on how it differs from the RL
work: mostly scripted rules with learned layers, not end-to-end RL. -->

## 6.3 Language-model agents in a shared world

As a contrast to Agon's rule of keeping language models out of the decision loop, we ran three
language-model agents (GPT-6.1 Sol, Gemini 3.8 Flash and Claude Opus 5.5) in one shared Minecraft
world through in-game day 10. The world kept running while the models generated responses, and
agents could respawn. Of the commands that could be scored, Claude completed the highest share
(46 of 58), Gemini the most (74 of 100) with the fewest deaths (3), and GPT 43 of 64 with 7 deaths;
170 further commands could not be scored. With one run in one world, these results are descriptive
only. They illustrate a point that also holds in our RL results: completing tasks and staying alive
are different outcomes and need separate measures. Du et al. (2023) use a language model to suggest
goals to RL agents; a planned follow-up here compares ten agents with private messages alone against
private messages plus a public board. <!-- Dylan: check wording; the summary called this project
"Common Ground" and "MARLCraft"; pick one name or leave it unnamed. -->
