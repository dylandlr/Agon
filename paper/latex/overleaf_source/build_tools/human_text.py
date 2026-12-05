"""Caption text supplied by Dylan (4 Dec, 19:39 attachment), with word-level factual corrections only.
Imported by build.py. Each correction is listed in CORRECTIONS for the record."""

FIG_CAPTIONS = {
    # key = figure file number in the draft; text = the caption Dylan supplied, as corrected
    "2": "The first graph on the left shows inter-agent violence by alpha at 10 million steps. "
         "On the right is the percentage of deaths caused by violence.",
    "1": "The second graph shows seeds at 10 million steps on the held out worlds. The line represents the mean "
         "of the seeds at that time. Some seeds are shown again at 20 million steps. The other policies described "
         "in section~\\ref{sec:4.4} are shown as dashed lines.",
    "4": "At 10 million steps, the third graph illustrates the reasons for agent mortality at each α in the held "
         "out worlds, as averaged across the 3 seeds.",
    "3": "The final graph depicts the average age of death of the agents in the training worlds. On the left, the "
         "α parameter is swept to 10 million steps, and the average over seeds is shown. On the right α is fixed at "
         "0.5 and 1 and the average of the 3 seeds is shown to 20 million steps (thick line) and for each seed "
         "individually (thin lines).",
}

TABLE_CAPTIONS = {
    "B": "Shows results of experiments 01, 02 and 04 for each seed. References (living ticks per death): on average "
         "190 with 8 random agents, 1,171 with 8 scripted foragers, 1,433 with 1 learner, and 2,275 with no harmful "
         "strikes.",
    "A": "At 10,000,000 agent steps, each α was evaluated on 32 held out worlds. The mean result over the 3 seeds at "
         "each α is shown below along with the lowest and highest seed.",
    "C": "Each of the 20,000,000 agent step runs continues its own 10,000,000 step run.",
}

CORRECTIONS = [
    # round of 4 Dec 19:39
    ("survival figure", "Each plotted point represents the mean of the seeds at that time",
     "The line represents the mean of the seeds at that time"),
    ("sweep table", "32 held out worlds evaluated each α", "each α was evaluated on 32 held out worlds"),
    # round of 4 Dec 19:13 (still in force where the text was not changed again)
    ("causes figure", "the reason for the death of each seed", "the causes of agent deaths at each α"),
    ("training figure", "the average is shown for each of the 3 seeds to 20 million steps", "the average of the 3 seeds is shown to 20 million steps"),
    ("development table", "(number of living ticks at time of each tick's death)", "(living ticks per death)"),
    ("sweep table", "the best α was determined on 3 hold out worlds", "each α was evaluated on 32 held out worlds"),
    ("sweep table", "The mean result for each of the 3 seeds at that α", "The mean result over the 3 seeds at each α"),
    ("sweep table", "the best and worst results for that seed", "the lowest and highest seed"),
    ("training table", "was preceded by a 10,000,000 step run", "continues its own 10,000,000 step run"),
]
