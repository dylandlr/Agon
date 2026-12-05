# Every change made to the text you supplied

Only the words shown changed. Everything else is as you sent it.

- Your 19:39 text exactly as sent: `build_tools/as_sent_1939.txt` in the LaTeX zip.
- Your 18:56 Section 6 text as sent: `sections/06_exploratory_work_as_sent.tex`.

## Round 3: the 19:39 file (all 40 passages)

17 changes, in 12 of the 40 passages. The other 28 passages went in exactly as sent. `build_tools/compare_1939.py` prints the word-by-word difference between your file and the paper; it shows these 17 changes and nothing else.

### Section 6

| Where | As sent | Now | Why |
| --- | --- | --- | --- |
| 6.1, Validation | "achievable in the real world" | "achievable in the world" | The nine checks run inside the simulator. Nothing was tested in the real world. |
| 6.1, The open gate | "No rock group has lasted" | "No band has lasted" | "Band" means the group of agents. |
| 6.2 | "8 member bands, expanding to about 24" | "8-member bands, expanding to about 24" | Bands start with about 8 members and grow to about 24. Without the hyphen it reads as 8 bands growing to 24. |
| 6.3, last sentence | "As Du et al. demonstrate, Goals are suggested to RL agents by (2023) using a language model" | "As Du et al. (2023) demonstrate, goals can be suggested to RL agents using a language model" | The citation was split in two and the year landed mid-sentence. |

### Captions

| Where | As sent | Now | Why |
| --- | --- | --- | --- |
| Figure 2 (survival) | "Each plotted point represents the mean of the seeds at that time." | "The line represents the mean of the seeds at that time." | The dots are single seeds. The line is the mean. `figures.py` labels them that way. |
| Table B (sweep) | "32 held out worlds evaluated each α" | "each α was evaluated on 32 held out worlds" | Subject and object were swapped. |

### Abstract

| As sent | Now | Why |
| --- | --- | --- |
| "To answer whether social behavior can emerge from survival pressure alone, Agon..." | "Agon asks whether social behavior can emerge from survival pressure alone." | Your sentence arrived cut off after "Agon". I put in the first sentence of the Introduction, which it paraphrased. Write your own if you want a different one. |
| "Survival fails at α = 1" | "Survival falls at α = 1" | At α = 1 survival is 956 living ticks per death against 310 at α = 0. It drops from the peak of 1,735; it does not fail. Section 1 says "falls". |

### Appendix A, "How it was chosen"

| Row | As sent | Now | Why |
| --- | --- | --- | --- |
| Observation and actions | "Follow the configuration; do not choose." | "Follow from the configuration; not chosen." | As sent it was an instruction to the reader. The row says these sizes are a consequence of the configuration. |
| Discount γ | "Simulator default, which is about 330 ticks." | "Simulator default, which is a horizon of about 330 ticks." | The default is γ = 0.997. 330 ticks is its horizon, 1 / (1 − γ). |
| Memory | "The simulator is set to its default configuration." | "The simulator's default." | Six features are switched off four rows up, so the simulator is not at its default configuration. Only this value is the default. |
| Evaluation | "performed significantly worse" | "performed far worse" | Section 4.5 says "we do not call its results significant". Section 4.3 says "far worse". |
| Evaluation | "Word count and seed:" | "World count and seed:" | It refers to the 32 worlds. |

### Appendix B

| As sent | Now | Why |
| --- | --- | --- |
| "Its training loop shares the structure of PureJaxRL" | "Its training loop follows the structure of PureJaxRL" | This is the code-credit line. "Shares" hides which way the borrowing went. Section 4.1 says "follows". |
| "he kept a version of the code unchanged, cut down to the minimum requirements" | "he kept a fixed version of the code, cut it down to the minimal configuration" | As sent it said the code was both unchanged and cut down. The record: the experiments sit on the code as of 18 October, configured down to what the paper calls the minimal configuration. |
| "the colony game of Section 6.2 copies RimWorld's linked-texture wall drawing" | "ports RimWorld's linked-texture wall drawing" | `colony-sim/docs/walls-rimworld-linked-atlas.md`: the implementation is written from scratch from the algorithm, and no RimWorld code or art is in the repository. "Copies" claims something that did not happen. |
| "The work was directed, the test decisions made and all claims are the responsibility of the authors." | "The work was directed and the test decisions were made by the authors, who are responsible for all claims." | As sent it did not say who directed the work. |

### Left as you sent it. Your call.

- **6.1, The open gate.** "No band has lasted longer than its original members" comes two sentences after "outlived all of the world's founders". The project record says both things, so I left it. A careful reader will see a contradiction.
- **6.1, Validation.** "Nine mechanical checks guarantee". The record says the checks "establish that key behaviors are possible". A passing check does not guarantee anything.
- **6.1.** "On day 31, one of the births survived for 54 days". The record: a child born on day 31 lived 54 days.
- **Table D caption.** "Explanation of reasons for choosing each of these values the same for every run in the α sweep." is not a sentence. It was the same in your 19:13 file.
- **Appendix A, Training length.** Still only "Checked afterwards by extending two α values to 20M." It does not say why 10M was chosen. The rubric asks how each value was arrived at. Section 4.2 has the reason: earlier baselines plateaued by 3 to 4M, and 10M let a full set of seeds run in one night.
- **Grammar I did not touch.** 6.1: "A single run ... and the evaluation ... yields"; "etc. with all nine passing"; "monitor them".

### Layout fix in the 12 pt PDF

Table D ran 109 pt past the bottom margin of the last page, and the page number printed on top of it. This was already wrong in the 12 pt PDF I sent at 19:20. I checked that build for overfull boxes and missed the float warning. The table is now set in 9 pt in that layout and fits the page. The two-column PDF was never affected.

## Open check, not something I can settle from here

Section 6.1 says one child "survived for 54 days and outlived all of the world's founders". That part matches the record. The record also says he lived "well past adulthood at 15". `experiment.py` counts adulthood as 15 × `days_per_bio_year`, and the `society30` preset sets `days_per_bio_year` to 40, which is day 600. Read `args.days_per_bio_year` in the 20M run's `history.json`. If it is 1 or missing, you may add "well past adulthood at 15 days". If it is 40, the child was about 1.4 years old and the paper should not say he grew up.

## Changes to Preston's sections

- Section 3.4: "0.75 and 1/." is now "0.75 and 1." (a stray slash).
- Figures and tables are numbered in the order they appear. His draft's Figures 2, 1, 4, 3 are now Figures 1, 2, 3, 4, and his Tables B, A, C are now Tables A, B, C. Only the numerals moved. `\draftnumberingtrue` in `preamble-common.tex` puts his numbers back.
- Nothing else. The word-for-word check against his Markdown was run again after this round and shows no other difference.

---

## Earlier rounds, kept for the record

Much of this text has since been reworded by you. The corrections below still hold wherever the meaning stayed.

### Round 2: captions (from the 19:13 file)

| Where | As sent | Then | Why |
| --- | --- | --- | --- |
| Causes-of-death figure | "the reason for the death of each seed" | "the causes of agent deaths at each α" | Seeds do not die. The figure shows what agents died of at each α. |
| Training figure | "the average is shown for each of the 3 seeds to 20 million steps (thick line)" | "the average of the 3 seeds is shown to 20 million steps (thick line)" | The thick line is one average over the three seeds. |
| Development table | "(number of living ticks at time of each tick's death)" | "(living ticks per death)" | The measure is all ticks lived divided by the number of deaths (Section 4.3). |
| Sweep table | "the best α was determined on 3 hold out worlds" | "each α was evaluated on 32 held out worlds" | 32 held-out worlds, and the table reports every α, not a best one. |
| Sweep table | "The mean result for each of the 3 seeds at that α" | "The mean result over the 3 seeds at each α" | One mean per α, taken over the seeds. |
| Sweep table | "the best and worst results for that seed" | "the lowest and highest seed" | The brackets are the lowest and highest seed. For violence, lowest is best. |
| Training table | "was preceded by a 10,000,000 step run" | "continues its own 10,000,000 step run" | Each 20M run is the same run resumed, not a second run. |

### Round 2: Appendix A, "How it was chosen" (from the 19:13 file)

| Row | As sent | Then | Why |
| --- | --- | --- | --- |
| Map | "the population density of most animal species would be realistic" | "the animal densities are the ones the world is tuned for" | The record says the densities are tuned for 8 agents on 32 × 32. It says nothing about realism. |
| 8 agents | "increasing the number of encounters to 8 gave more opportunities" | "using 8 agents gave more encounters and more opportunities" | 8 is the number of agents. |
| Features switched off | "adding more encounters also added very little complexity" | "these features added choices but very little complexity" | The row is about the switched-off features, not encounters. |
| Base reward | "the number of encounters was left unchanged" | "the simulator's survival reward was left unchanged" | The row is about the reward. |
| Social reward channels | "each agent's reward would depend on the fortunes of other agents" | "otherwise each agent's reward would depend on the fortunes of other agents" | As sent it said the reward does depend on others. The channels are off so that it does not. |
| Encoder | "the convolution based encoder ran 35% faster" | "the MLP encoder ran 30% faster than the convolution based encoder" | Direction and number were both wrong: 1,763 (MLP) against 1,352 (convolution) agent-steps per second. |
| Learning rate | "Initially set to this value by the simulator to allow easy stopping and starting" | "Initially set to this value by the simulator; it is kept constant to allow easy stopping and starting" | The value is the default. Keeping it constant is what allows resuming. |
| Replica worlds | "Increasing from 4 to 8 agents" | "Increasing from 4 to 8 worlds" | These are parallel worlds, not agents. |
| Replica worlds | "16 of the 64 available training runs exceeded" | "16 worlds exceeded" | 16 worlds ran out of GPU memory. There were no 64 runs. |
| Policy sharing | "the other actions were sampled to collect data to set α to use in later runs" | "the agents' weights were averaged after every update in all later runs" | Nothing like the sent clause happened. Weight averaging was added after the first baseline failed. |

Not put in the paper: "The values in the 'How it was chosen' column are from Sections 3 and 4." That is backwards. The Value column comes from Sections 3 and 4; the reasons come from the experiment 01 record.

### Round 1: Section 6 (from the 18:56 file)

| # | As sent | Then |
| --- | --- | --- |
| 1 | "I've written … I've left" | "we've written … we've left" |
| 2 | "slight real world cost" | "slight real cost" |
| 3 | "once mating is achieved in a small test world" | "once mating lasts in a small test world" |
| 4 | "(3 starved to death and 2 died of disease)" | "(3 of the mothers starved to death and 2 died of disease)" |
| 5 | "of losing up to 90% of their food or water" | "of having their food or water drop to a low level" |
| 6 | "Women are 8 times more efficient at losing body fat than gaining body fat." | "Body fat is lost 8 times faster than it is regained." |
| 7 | "No mother starved to death." | "No mother starved while nursing." |
| 8 | "(well past the average lifespan of 15 years on this world)" | removed; see the open check |
| 9 | "died of dehydration and cold respectively as infants" | "died as infants, two of thirst and one of cold" |
| 10 | "95-100% of the time" | "95-100% of that winter" |
| 11 | "regardless of the environment" | "whether or not they are cold" |
| 12 | "setting where the only possible action is to seek shelter or stay" | "setting where cold snaps are safe only under cover" |
| 13 | "able to easily exceed" | "able to exceed" |
| 14 | "the average number … the average increased to 413 … these averages" | "the number … across the worlds … the number increased to 413 … these numbers" |
| 15 | "scripted rules which the colonists can customize" | "scripted rules with a personal layer that each colonist learns" |
