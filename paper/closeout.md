# Closeout: outstanding tasks (master list)

**Status 2026-12-04, 23:20:** paper submitted, built from `paper/latex/overleaf_source/`. The submitted PDF
(`paper/latex/CSCE642_term_paper-FINAL.pdf`) is kept local only: it carries both UINs, which stay
off GitHub (the repo copy of `main.tex` omits them). Left: each author's private role statement; Dylan's own
upload; check the video is unlisted (not private).

Started 2026-12-04, evening. Paper due 2026-12-04, 11:59 PM.

**Master copy:** Dylan's LaTeX in `paper/latex/source/`, **two-column IEEE layout (`main.tex`)**.
All text edits are made here, in the `.tex` files. Then the source goes to Overleaf once, for
building and layout-only fixes. The Markdown drafts (`paper/0*.md`) are history and are no longer
edited.

Each item gets a check when done. "Owner" is who has to act; "Claude" items wait only for a go-ahead.

---

## 1. From the review of Dylan's LaTeX

### Placeholders (before the final build)
- [x] UINs for both authors on the title page. *Owner: Preston, Dylan*
- [x] Unlisted YouTube link on the title page. *Owner: Preston, Dylan*
- [x] Code link: point to the `minimal-baseline` branch (the experiments live there), not just the
      repo. *Owner: Claude (edit), Preston (confirm URL)*
- [x] Push `minimal-baseline` (31 commits ahead of GitHub as of this list). *Owner: Preston*
- [x] Turn off the red draft notes for the final build: `\draftnotesfalse` in
      `preamble-common.tex`. *Owner: Claude, last step*

### Edits Claude can make in the .tex
- [x] Appendix A, "Seeds" (to confirm): 0, 1 and 2, three per condition as the proposal promised;
      none selected or discarded.
- [x] Appendix A, "Evaluation" (to confirm): 32 held-out worlds (seed 12345), the same worlds as
      the reference policies in experiment 01.
- [x] Appendix A note "confirm that the sweep kept experiment 01's settings": yes, except weight
      averaging from experiment 02 onward. Say so and remove the note.
- [x] Appendix A, "Training length": add why 10M was chosen (earlier baselines plateaued by 3–4M;
      10M let a full set of seeds run in one night; §4.2).
- [x] Table D caption is not a sentence: "Settings shared by every run in the α sweep, and how each
      value was chosen."
- [x] Figure captions:
  - [x] Drop "the first / second / third / final graph" wording (figures are numbered now).
  - [x] Survival figure: "some seeds are shown again at 20M" → all three α = 0.5 and α = 1 seeds,
        hollow markers.
  - [x] Violence figure: the left panel is strikes landing on other agents per 1,000 agent-ticks,
        not "violence".

- [x] Also fixed: §5.2 "Even a small group weight nearly ends the fighting" → "sharply reduces"
      (α = 0.25 still has 17% violent deaths; same fix as §1 and §7).

### Needs Preston's confirmation
- [x] Appendix B, Preston's role. As written: "cut it down to the minimal configuration and added
      the features required for the experiments". `lifesim/` was never changed (one code version
      for every run). Proposed: "Preston Piercey ran the α study on a fixed version of the code
      (18 October), configuring it to the minimal configuration and writing the experiment scripts
      in `experiments/` without changing the simulator." *Owner: Preston* Applied.
- [x] Appendix B, AI assistance sentence ("Claude AI wrote most of the code and drafted text for
      this report"): the authors' statement to make; both confirm. *Owner: Preston, Dylan*
      Kept as written (AI use is permitted for the final project; matches the survey).

---

## 2. Dylan's correctness items (§6, from his `fact-corrections_1.md` and our review)

**10 PM fallback (agreed):** if Dylan has not answered the contradiction and adulthood items by
10 PM, remove "and outlived all of the world's founders" (§6.1) and any "grew up"/adulthood wording.
Sent to Dylan by Preston at about 21:00. Answered: the child did outlive the founders (the
"no band lasted longer" sentence was wrong) and died as a child. Fixed in Overleaf and the local copy.

Also fixed with the wording items: "results in a reward when executed" → "pays off when performed"
(the full world rewards well-being, not behaviors; "reward" contradicted §3).

- [x] §6.1, contradiction: "No band has lasted longer than its original members" vs "one of the
      births ... outlived all of the world's founders". Both cannot stand as written. *Owner: Dylan*
- [x] §6.1, adulthood check: read `args.days_per_bio_year` in the 20M run's `history.json`. If 40,
      the child was about 1.4 years old; the paper must not say it grew up. *Owner: Dylan*
- [x] §6.1, "Nine mechanical checks guarantee" → "establish". *Owner: Dylan (or Claude with OK)*
- [x] §6.1, "women remained thin" → "females remained thin" (the text says "females" just
      before). *Owner: Dylan (or Claude with OK)*
- [x] §6.1, "On day 31, one of the births survived for 54 days": the record says a child born on
      day 31 lived 54 days. *Owner: Dylan*
- [x] §6.1, grammar left untouched: "A single run ... and the evaluation ... yields"; "etc. with
      all nine passing"; "monitor them". *Owner: Dylan (or Claude with OK)*
- [x] §6.3, project name (left unnamed): "Common Ground" / "MARLCraft", or leave unnamed (currently unnamed).
      *Owner: Dylan*

---

## 3. Whole-draft sweep

### Revisit
- [x] ~~§3 figure: one frame from the playback page (band, water, a predator); check that the
      playback tool still loads our checkpoints.~~ Dropped (21:10, time).
- [x] ~~§3.1: check facts against the current README on Dylan's `ecology` branch (needs
      `git fetch origin ecology`; read only the relevant parts).~~ Skipped (Dylan wrote and reviewed it).
- [x] Credit-assignment reading: stays in §5.4 (hedged, next to Figure 4; §7.1 returns to it).

### Preflight checks
- [x] References: every entry cited and every citation listed. Checked 21:10: 21 keys in
      `references.bib`, all 21 cited, none missing; every `\ref` has a `\label`. Recheck if §6 changes.
- [x] American spelling throughout (checked 21:10, none found); titles keep their published spelling (Lu et al., 2022,
      "Discovered policy optimisation").
- [x] Numbers in the text match the tables and figures (§1–5, 7, 8: word-for-word equal to the
      checked Markdown; Tables A–C equal to `tables.md`; figures byte-identical). §6 numbers are Dylan's.
- [x] Cross-references (`\ref`) resolve after trimming (no "??" in the PDF).
- [x] Guidelines: GitHub link and video link at the top; ≥10 citations; code credit; good and bad
      points; at least one experiment with a statistical measure; every parameter with how it was
      chosen; proofread and spell-checked.

### Trims (two-column layout: the page target changes; decide after the first build)
- [x] §2 first (~750 → ~550 words): in §2.2 keep Peysakhovich & Lerer and McKee et al.; Hughes and
      Jaques to one clause; the critic explained-variance sentence to §5.4 or out. In §2.1, Neural
      MMO and Melting Pot to one sentence each.
- [x] Not needed (11 pages two-column): §3 and §4 to about 1.5 single-column pages each (§4: reference policies and run list could
      become a table).
- [x] Not needed: §5: Table A in full in the appendix with a short version in §5, if space requires.
- [x] Also fixed in §7: explained variance dropped as evidence (it is low at every α > 0, not
      only α = 1); "joint hunting never appeared" → "at any α > 0".
- [x] §7.1: utilitarian paragraph kept (Preston to lightly reword).
- [x] §7.3: less specific (drop the α = 0 seed-origin and seed-reproducibility details unless
      space allows).
- [x] §7.4: keep the call-back to the hypothesis; drop the list of what moved.

---

## 4. After the paper (not before)
- [x] Codebase for submission: README with a brief guide to running the code (guideline 1), which
      branch to link, what to clean up. *Owner: Preston, decide after the paper*
- [x] Commit the finalized LaTeX source to the repo (without `Zone.Identifier` files).
- [ ] Each author's private statement of roles (submitted individually, outside the paper).
- [x] 5-minute video (link in the paper; check it is unlisted, not private).
