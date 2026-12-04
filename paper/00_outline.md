# Paper outline (draft for review, 2026-12-03)

**Working title:** *How Much Should an Agent Care About the Group? Reward Sharing, Violence and
Survival in a Multi-Agent Survival World* (alternative: *Agon: Eos — The Dose of Group Reward*)

**Target:** 10–12 pages, 1.5-spaced 12 pt, conference-paper style. Final assembly in Google Docs,
exported to one PDF. Drafts are Markdown in `paper/`, one file per section; figures in `paper/figures/`.

**First page must carry:** title; Preston Piercey (UIN), Dylan De La Rosa (UIN); GitHub link;
unlisted YouTube link (5-minute video).

**Central question (settled 2026-12-04):** In multi-agent reinforcement learning, how does α, the
weight each agent places on the group's mean reward instead of its own, change inter-agent violence,
cooperation and group survival?

**Scope (stated right after the question in §1):** we answer it in a reduced survival world, with
decentralized learners that share one policy by weight averaging. Sharing changes how the agents
learn, not what they are rewarded for: at α = 0 they are still selfish learners. α is the only
social term in the reward.

**Terms:** "friendly fire off" = the harmless-strikes condition (strikes on other agents do no
damage; 04). Used when describing the development path and as a reference policy.

**One-sentence answer (from the results so far):** any group reward (α ≥ 0.25) nearly ends
violence and multiplies survival by 3–6× over selfish agents; survival peaks at intermediate α
(0.5–0.75) and falls at α = 1, where agents die of thirst. That fits a credit-assignment cost of
diluting one's own reward; the α = 1 drop narrows but does not close with twice the training.

---

## Page budget

| § | Section | Pages | Owner | Source material |
| --- | --- | --- | --- | --- |
| — | Abstract | 0.25 | Preston + Claude | written last |
| 1 | Introduction and motivation | 1 | Preston + Claude | proposal, Dylan summary 1 (Agon question) |
| 2 | Related work | 1.5 | Preston + Claude | literature survey, condensed |
| 3 | Environment and problem formulation | 1.5 | Preston + Claude (+ Dylan on the full world) | `lifesim`, 01 README |
| 4 | Methods | 1.5 | Preston + Claude | 01/02/04/05 READMEs |
| 5 | Results | 3 | Preston + Claude | 05 results, Figs 1–3, tables |
| 6 | Exploratory work | 1.5 | **Dylan** | Dylan summaries |
| 7 | Discussion: strengths and limitations | 1 | Preston + Claude | — |
| 8 | Conclusion and future work | 0.5 | all | — |
| — | References | ~1 (excluded from the count?) | — | survey's 19 + additions |
| — | Appendix: parameters and sources; code and assistance statement | 0.5–1 | Preston + Claude | decisions logs |

---

## 1 Introduction and motivation
- The Agon question: do social behaviours emerge from survival pressure alone, with nothing
  human built in (no LLM in the loop, no reward for cooperation itself)?
- The specific lever this paper tests: reward sharing. Mixing each agent's reward with the group
  mean (α) is the simplest knob between selfish and fully cooperative incentives.
- Why it isn't obvious: more α aligns incentives but dilutes each agent's own learning signal
  (credit assignment). So either "more is better" or an interior optimum is plausible.
- Contributions:
  1. A dose-response sweep α ∈ {0, 0.25, 0.5, 0.75, 1}, 3 seeds each, held-out evaluation.
  2. Baselines that locate the result: random, scripted, one agent alone, harmless strikes.
  3. A training-length check (20M) on the two contested α values.
  4. The diagnostic path that led there (01 → 02 → 04 → 05): the learner was fixed before the
     incentive was tested.

## 2 Related work
Condensed from the survey; **numbers corrected to the pooled values.**
- Sequential social dilemmas and common-pool resources: Leibo 2017, Perolat 2017, Hughes 2018,
  Leibo 2021 (Melting Pot).
- Reward sharing and social preferences: Peysakhovich & Lerer 2018, McKee 2020 (SVO), Jaques 2019
  (social influence), Hughes 2018 (inequity aversion). → our α is the simplest member of this family.
- Independent vs shared vs centralized learners: de Witt 2020 (IPPO), Yu 2022 (MAPPO),
  Foerster 2018 (COMA), Sunehag 2018 (VDN), Gupta 2017 (parameter sharing), McMahan 2017
  (federated averaging ↔ our weight averaging).
- Foundations used: Schulman 2017 (PPO), Schulman 2016 (GAE), Ng 1999 (shaping; our reward
  shaping uses γ-consistent potentials).
- Open-ended survival worlds: Suarez 2019 (Neural MMO), Du 2023, Lu 2022, Ndousse 2021 (social
  learning).
- **Course readings to tie in** (need your list): Sutton & Barto chapters on policy gradients,
  actor-critic, function approximation, POMDPs; any MARL lecture readings.

## 3 Environment and problem formulation
- 3.1 The Agon: Eos world, briefly (Dylan's description, ~1 paragraph): JAX grid world, bodies,
  seasons, 11 × 11 view, ~75 actions.
- 3.2 The minimal configuration used for every experiment here: 8 agents, 32 × 32 map, survival
  reward, fixed population (no reproduction); what is switched off, and why (01 decisions).
- 3.3 **Problem formulation**, the explicit sequential decision problem: a partially observable
  stochastic game. State, each agent's observation, action set, transitions, reward, γ = 0.997,
  episode end = own death or year's end; why memory (GRU) is needed.
- 3.4 Reward and α mixing: `r_i' = (1 − α) r_i + α · mean_j r_j`, where the mean includes i itself
  (own weight 0.78 / 0.56 / 0.34 / 0.125); returns stop at the agent's own death.
- Figure (optional): one screenshot from the playback page.

## 4 Methods
- 4.1 Learner: recurrent IPPO (GRU + MLP encoder), GAE; **approximate parameter sharing** by
  averaging weights and Adam moments after every update (= federated averaging; measured spread
  ≤ 0.00024). Not MAPPO: no centralized critic.
- 4.2 Training settings: 10M agent-steps per run, 3 seeds; constant learning rate; the 20M runs
  are the 10M checkpoints resumed for another 10M (equivalent to one 20M run: no schedule to restart).
- 4.3 Evaluation: 32 held-out worlds (seed 12345), stochastic play; **pooled living ticks per
  death** (definition and why: it counts every death, unlike mean age).
- 4.4 Baselines: random, scripted forager, one agent alone (solo), harmless strikes (04).
- 4.5 Statistics: seeds as points, mean and range; the pre-registered seed-gap rule (means must
  differ by more than the larger range); criteria written before results (commit `6061154`).
  State honestly: n = 3, no significance test at that n.

## 5 Results
- 5.1 Baselines and the path to 05: 01 (independent learners plateau at ~300), 02 (sharing
  fixes the learner, violence > half of deaths), 04 (harmless strikes ~2,300; α = 1 nearly ends
  violence). Table B.
- 5.2 Violence by α: Fig 2; strikes and violent deaths fall mostly by α = 0.25.
- 5.3 Survival by α: Fig 1; every α > 0 beats α = 0; peak at 0.5 (1,735); α = 1 at 956;
  pairwise table by the seed-gap rule. Table A.
- 5.4 What kills agents at each α: violence falls while thirst rises (13% → 42% at α = 1). The
  credit-assignment reading.
- 5.5 Cooperation measures: deterrence and huddling jump at α = 0.25; gifts noisy; no large-prey
  hunts at any α. Be honest that "cooperation" is mostly huddling and deterrence.
- 5.4 also gets Fig 4 (causes of death by α).
- 5.6 Training length: Fig 3; three 20M pairs: α = 1 rises 956 → 1,270 (thirst 42% → 19%), α = 0.5
  rises 1,735 → 1,955; no α = 1 run reaches α = 0.5's 20M range, so the dip is partly slower learning
  and partly lasting. Table C.

## 6 Exploratory work (Dylan)
- 6.1 Full-world progress: validation checks (9/9), mating learned, first births in the
  continuous world, no band outlasting its founders yet, cold as the main killer, the cold arena.
  Report as preliminary, with seed counts.
- 6.2 The game version (colony sim): a short paragraph; mostly scripted, with learned layers.
- 6.3 LLM agents in Minecraft (MARLCraft): a short paragraph; a single descriptive run; a
  contrast to Agon's rule of no LLM in the loop.

## 7 Discussion: strengths and limitations
- Strengths: a clean dose-response design, held-out evaluation, criteria written in advance,
  baselines on both sides, the learner fixed before the incentive was tested.
- Limitations: a reduced world (no reproduction, fixed 8 agents); 3 seeds; 10M steps (α = 1
  still learning); one food level; cooperation measures are coarse; no centralized-critic
  comparison; α mixing's self-inclusion.
- Relation to the proposal: what was promised (the α sweep at 3 seeds: delivered) versus what
  moved (scarcity and reproduction deferred; why).

## 8 Conclusion and future work
- The full experiment in Dylan's full world: α × food abundance × 3 seeds once bands persist;
  a centralized critic (MAPPO) at α = 1; scarce food; imitation.

## Appendix
- A. Parameters and where each value came from (inherited default / chosen in experiment NN /
  trial and error, with counts).
- B. Code and assistance statement: what `lifesim` builds on (JAX, Flax, Optax, …), what is ours,
  and how AI assistance was used.

---

## Open questions for you (and Dylan)
1. Title: either of the above, or your own?

Those are good, and here's what I came up with: "Agon: Eos — Final Paper — A Study of MARL Group Reward Dosing and Behavioral Impacts". Probably any of them will do, and we don't have to nail it down unless you strongly resonate with one.

2. Was `lifesim` written by the two of you, or adapted from existing code? (For appendix B.)

I believe that it was created by Dylan using just PureJaxRL with AI assistance. After a while, I kept a fixed version and we whittled it down and added features to build the experiments that we have done. Mostly Dylan's creation though, and he has continued to extend it with the exploratory work.

3. "Common Ground" in the Minecraft summary: an older name for Agon? Use one name throughout.

Honestly I'm not sure where common ground came from, this is the first that I have seen it. I think it is newer than Agon, and is to demonstrate that it is truly a different environment.

4. Course readings to cite: which textbook chapters or papers from the syllabus?

Wherever it is appropriate, we can go ahead and cite the text or papers. We can also just say in the related work that our ideas and approach were informed by the text and reference it there.

5. Do references count toward the 10–12 pages?

I wouldn't worry about the references counting on the page limit, I feel like it is separate.

6. Dylan's reward (well-being + kin term) differs from ours: §3.1 describes his world, §3.2–3.4
   state what our runs used. OK?

I think that is just fine as long as we are clear about the differences and why we did what we did. Ours was to maintain high signal between alpha dose and observed behaviors. He was more focused on the collaborative aspect and more complex behaviors.


## Preston's Thoughts

### Overall 
- Overall structure & page budget is golden. That is extremely close to what I came up with myself when thinking about it and sketching offline. I allotted pages slightly differently to make it to 12 before refs and appendix, but I'm sure it will change as we go. Let me know if you want my page budgeting, but it is largely similar.

- Could be worth adding a table of contents to give the grader easy navigation/reference structure for the doc. (Not counted towards page limit.)

- Stylistically, I want the feel of the report to be fairly similar to the literature review and the proposal. I liked the voicing, framing, and overall writing style and would like if we could carry it through to this if possible. I'm not sure how easy that is to control.

### Specifics
- On the central question: I think it is now better posed as "Central question: how does α, the weight on group reward, change cooperation, violence and group survival under multi-agent learning?", because we ended up using the weight averaging trick for our networks to get them to learn. However, let me know if you disagree or want to push back, even if it is slight. I think this is a key element that will shape how we frame the paper.

- One sentence answer checks out. I think this is a solid claim and captures what we are trying to say. Could potentially add "interagent violence" instead of "violence", but that is particular.

- I'd like to add a paragraph on the behavior and how performance changed after turning off friendly fire. Between this and fixing the learner, these were two highly influential things that shaped the way the baseline progressed.

- One thing worth considering: we chose to fix the learner for a few reasons, but the primary one was weak survival. Survival was a lagging indicator of a lack of learning for the majority of agents, and we went from there to decide next steps.
## To revisit after the full draft
- [ ] §3 figure: one frame from the playback page (band, water, a predator); check that the
      playback tool still loads our checkpoints.
- [ ] §3.1 and §6: check facts against the current README on Dylan's `ecology` branch (needs
      `git fetch origin ecology`; read only the relevant parts).
- [ ] Trim §3 and §4 to about 1.5 pages each once the total length is known.
- [ ] Credit-assignment reading (§5.4): keep in Results as "we read this as", or move to the
      Discussion as a hypothesis. Both fit.
- [ ] §5 length: Table A in full in the appendix with a short version in §5; figures at half
      width, two to a row.

## Preflight checks (whole draft)
- [ ] References: every entry cited in the text and every citation listed. Du et al. (2023) is now
      cited in §6.3 and Ndousse et al. (2021) in §8; recheck after Dylan edits §6.
- [ ] American spelling throughout (behavior, neighbor, program). Exception: titles as published,
      e.g. Lu et al. (2022), "Discovered policy optimisation".
- [ ] Numbers in the text match `paper/tables.md` and the figures.
- [ ] Section cross-references (Section 5.x) still point to the right place after trimming.
- [ ] Trimming pass: target is flexible (12 not a hard cap; 15–20 likely with Dylan's §6).
- [x] §7: one line on the utilitarian reading (α = 1 is average utilitarianism; it did worse by its
      own measure, a learning result, not an ethical one), next to the credit-assignment reading.
- [ ] Trim §2 first (target ~1.5 pages, from ~750 words to ~550). In §2.2 keep Peysakhovich & Lerer
      (same formula) and McKee et al. (lazy agents); cut Hughes and Jaques to one clause; the critic
      explained-variance sentence moves to §5.4 or goes. In §2.1, Neural MMO and Melting Pot can
      each shrink to one sentence.
- [ ] Trim §7.1's utilitarian paragraph to one sentence or reword (Preston likes it; it does not
      drive the paper).
- [ ] Trim §7.3: less specific (drop the α = 0 seed-origin detail and the seed-reproducibility
      detail unless space allows).
- [ ] Trim §7.4: keep the call back to the hypothesis, drop the list of what moved.
