"""Figures and tables for the final report, built only from committed results files.

    python paper/figures.py            # writes paper/figures/*.png and paper/tables.md

Every number comes from experiments/*/results/{eval.json, analysis_a8.json, analysis_a1.json,
<run>/history.json}. Living ticks per death are pooled: all living ticks / all deaths, from the
per-agent lifespans and death counts in the analysis files (held-out worlds, seed 12345,
stochastic play).
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"

# Runs per condition (10M agent-steps unless noted)
ALPHA_RUNS = {
    0.0: [("05", "alpha000_s0"), ("02", "s1"), ("05", "alpha000_s2")],
    0.25: [("05", "alpha025_s0"), ("05", "alpha025_s1"), ("05", "alpha025_s2")],
    0.5: [("05", "alpha050_s0"), ("05", "alpha050_s1"), ("05", "alpha050_s2")],
    0.75: [("05", "alpha075_s0"), ("05", "alpha075_s1"), ("05", "alpha075_s2")],
    1.0: [("04", "alpha1_s0"), ("04", "alpha1_s1"), ("05", "alpha100_s2")],
}
# 20M runs: each is its 10M run (BASE) resumed for another 10M
LONG_RUNS = {1.0: [("05", f"alpha100_s{s}_20m") for s in range(3)],
             0.5: [("05", f"alpha050_s{s}_20m") for s in range(3)]}
BASE = {"alpha100_s0_20m": ("04", "alpha1_s0"), "alpha100_s1_20m": ("04", "alpha1_s1"),
        "alpha100_s2_20m": ("05", "alpha100_s2"), "alpha050_s0_20m": ("05", "alpha050_s0"),
        "alpha050_s1_20m": ("05", "alpha050_s1"), "alpha050_s2_20m": ("05", "alpha050_s2")}
# Causes of death: the five most common in their own slots, the rest pooled as "other"
CAUSES = ["violence", "thirst", "starvation", "cold", "disease"]
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # reference categorical slots 1-5
OTHER = "#b3b3b3"
DIRS = {"01": "01_minimal_baseline", "02": "02_shared_baseline", "04": "04_conflict_and_group_reward",
        "05": "05_alpha_dose"}

# Reference palette (dataviz skill): one blue ramp for the ordered alpha dose; grays for references
BLUE = {0.0: "#84b9f3", 0.25: "#519ced", 0.5: "#257de0", 0.75: "#1757ac", 1.0: "#0e3d7e"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 200,
    "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def load(exp: str):
    d = EXP / DIRS[exp] / "results"
    ev = {(x["run"], x["mode"]): x for x in json.load(open(d / "eval.json"))["evaluations"]}
    an = {x["policy"]: x for x in json.load(open(d / "analysis_a8.json"))["analyses"]}
    return ev, an


CACHE = {e: load(e) for e in DIRS}


def pooled(per_agent) -> float:
    return sum(l * n for l, n in zip(per_agent["lifespan"], per_agent["deaths"])) / sum(per_agent["deaths"])


def measures(exp: str, run: str) -> dict:
    ev, an = CACHE[exp]
    x, a = ev[(run, "stochastic")], an[run]
    deaths = x["deaths"]
    n = sum(deaths.values())
    p = x["per_1000_agent_ticks"]
    return {
        "living": pooled(a["per_agent"]),
        "worlds": x["share_of_worlds_reaching_year_end"],
        "alive": x["share_alive_at_episode_end"],
        "global": x["global_reward_per_world_day"],
        "strikes": p["strikes_on_agents"],
        "violence": deaths.get("violence", 0) / n,
        "thirst": deaths.get("thirst", 0) / n,
        "gifts": p["gifts"],
        "deterred": p["deterred"],
        "company": x["in_company_share"],
        "huddle": x["winter_huddle_share"],
        "large_prey": x["large_prey_kills"],
        "critic_ev": a["critic"]["explained_variance"],
        "causes": {c: deaths.get(c, 0) / n for c in CAUSES},
    }


def exists(exp, run):
    return (run, "stochastic") in CACHE[exp][0] and run in CACHE[exp][1]


def references() -> dict:
    _, an8 = CACHE["01"]
    an1 = {x["policy"]: x for x in json.load(open(EXP / DIRS["01"] / "results" / "analysis_a1.json"))["analyses"]}
    harmless = [pooled(CACHE["04"][1][r]["per_agent"]) for r in ("harmless_s0", "harmless_s1")]
    return {"Random (8 agents)": pooled(an8["random"]["per_agent"]),
            "Scripted forager (8)": pooled(an8["scripted"]["per_agent"]),
            "One learner alone": pooled(an1["solo_s0"]["per_agent"]),
            "Harmless strikes, α = 0": st.mean(harmless)}


def fig_survival(M, refs):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = sorted(M)
    means = [st.mean(m["living"] for m in M[a]) for a in xs]
    ax.plot(xs, means, color=BLUE[0.5], lw=2, zorder=2)
    for a in xs:
        vals = [m["living"] for m in M[a]]
        ax.scatter([a + 0.012 * (i - (len(vals) - 1) / 2) for i in range(len(vals))], vals, s=36, color=BLUE[a], edgecolor="white", linewidth=1.5, zorder=3)
    for a, runs in LONG_RUNS.items():
        for e, r in runs:
            if exists(e, r):
                ax.scatter([a + 0.045], [measures(e, r)["living"]], s=40, facecolor="white",
                           edgecolor=BLUE[a], linewidth=2, zorder=4)
    for name, v in refs.items():
        ax.axhline(v, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(1.04, v, f"{name}  {v:,.0f}", va="center", ha="left", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.set_xticks(xs, [f"{a:g}" for a in xs])
    ax.set_xlabel("α  (weight on the group mean reward)")
    ax.set_ylabel("Living ticks per death")
    ax.set_ylim(0, 2600)
    ax.set_title("Survival on held-out worlds by α (dots: seeds at 10M; line: 10M mean;\nhollow: the same seeds at 20M)",
                 fontsize=10, color=INK, loc="left")
    fig.savefig(FIG / "fig1_survival_by_alpha.png")
    plt.close(fig)


def fig_violence(M):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    xs = sorted(M)
    for ax, key, label, scale in [(axes[0], "strikes", "Strikes on agents per 1,000 agent-ticks", 1),
                                  (axes[1], "violence", "Deaths by violence (%)", 100)]:
        ax.plot(xs, [st.mean(m[key] for m in M[a]) * scale for a in xs], color=BLUE[0.5], lw=2, zorder=2)
        for a in xs:
            vals = [m[key] * scale for m in M[a]]
            ax.scatter([a] * len(vals), vals, s=36, color=BLUE[a], edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xticks(xs, [f"{a:g}" for a in xs])
        ax.set_xlabel("α")
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_violence_by_alpha.png")
    plt.close(fig)


def smooth(v, k=6):
    return [st.mean(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]


def history(exp, run):
    """Logged rows, without a final row that covers fewer than 10 updates (a 20M run ends at 2441)."""
    rows = json.load(open(EXP / DIRS[exp] / "results" / run / "history.json"))["history"]
    return [r for r in rows if r["update"] % 10 == 0]


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    ax = axes[0]
    for a, runs in ALPHA_RUNS.items():
        hs = [[r for r in history(e, r) if r["agent_steps"] <= 1.0e7] for e, r in runs]
        n = min(len(h) for h in hs)
        x = [hs[0][i]["agent_steps"] / 1e6 for i in range(n)]
        y = smooth([st.mean(h[i]["mean_age_at_death"] for h in hs) for i in range(n)])
        ax.plot(x, y, color=BLUE[a], lw=2)
        ax.text(x[-1] + 0.2, y[-1], f"α = {a:g}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 11.8)
    ax.set_xlabel("Agent-steps (millions)")
    ax.set_ylabel("Mean age at death (training worlds)")
    ax.set_title("Training, mean over seeds", fontsize=10, color=INK, loc="left")
    ax = axes[1]
    for a, runs in LONG_RUNS.items():
        hs = [history(e, r) for e, r in runs]
        for h in hs:
            ax.plot([row["agent_steps"] / 1e6 for row in h], smooth([row["mean_age_at_death"] for row in h], k=10),
                    color=BLUE[a], lw=0.8, alpha=0.45)
        n = min(len(h) for h in hs)
        x = [hs[0][i]["agent_steps"] / 1e6 for i in range(n)]
        y = smooth([st.mean(h[i]["mean_age_at_death"] for h in hs) for i in range(n)], k=10)
        ax.plot(x, y, color=BLUE[a], lw=2, label=f"α = {a:g} (mean of {len(hs)} seeds; thin: each seed)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.axvline(10, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(0, 20.5)
    ax.set_xlabel("Agent-steps (millions)")
    ax.set_title("Extended to 20M", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_training.png")
    plt.close(fig)


def fig_causes(M):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = sorted(M)
    pos = range(len(xs))
    bottom = [0.0] * len(xs)
    shares = {c: [100 * st.mean(m["causes"][c] for m in M[a]) for a in xs] for c in CAUSES}
    shares["other"] = [100 - sum(shares[c][i] for c in CAUSES) for i in pos]
    for c, col in list(zip(CAUSES, CAT)) + [("other", OTHER)]:
        ax.bar(pos, shares[c], 0.62, bottom=bottom, color=col, edgecolor="white", linewidth=2,
               label=c if c != "other" else "other (injury, fall, predation, …)")
        for i in pos:
            if shares[c][i] >= 8:
                ax.text(i, bottom[i] + shares[c][i] / 2, f"{shares[c][i]:.0f}%", ha="center", va="center",
                        fontsize=8, color=INK)
        bottom = [b + s for b, s in zip(bottom, shares[c])]
    ax.set_xticks(list(pos), [f"{a:g}" for a in xs])
    ax.set_xlabel("α")
    ax.set_ylabel("Share of deaths (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Causes of death on held-out worlds by α (mean over 3 seeds, 10M)",
                 fontsize=10, color=INK, loc="left")
    fig.savefig(FIG / "fig4_causes_by_alpha.png")
    plt.close(fig)


def pct(v):
    return f"{100 * v:.0f}%"


def tables(M, refs):
    rows = [("Living ticks per death", "living", lambda v: f"{v:,.0f}"),
            ("Worlds with a survivor at year end", "worlds", pct),
            ("Individuals alive at year end", "alive", pct),
            ("Global reward per world-day", "global", lambda v: f"{v:.2f}"),
            ("Strikes on agents per 1,000 agent-ticks", "strikes", lambda v: f"{v:.1f}"),
            ("Deaths by violence", "violence", pct),
            ("Deaths by thirst", "thirst", pct),
            ("Predators deterred per 1,000 agent-ticks", "deterred", lambda v: f"{v:.2f}"),
            ("Winter huddling", "huddle", pct),
            ("Time in company", "company", pct),
            ("Gifts per 1,000 agent-ticks", "gifts", lambda v: f"{v:.2f}"),
            ("Large prey killed (per evaluation)", "large_prey", lambda v: f"{v:.1f}"),
            ("Critic explained variance", "critic_ev", lambda v: f"{v:.2f}")]
    xs = sorted(M)
    out = ["# Tables for the final report", "",
           "Generated by `paper/figures.py` from committed results; do not edit by hand.", "",
           "## Table A: alpha sweep, 10M agent-steps (seed mean, with min-max over seeds)", "",
           "| Measure | " + " | ".join(f"α = {a:g} ({len(M[a])})" for a in xs) + " |",
           "| --- |" + " --- |" * len(xs)]
    for name, k, f in rows:
        cells = []
        for a in xs:
            v = [m[k] for m in M[a]]
            sep = " to " if min(v) < 0 else "–"
            cells.append(f"{f(st.mean(v))} ({f(min(v))}{sep}{f(max(v))})")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out += ["", "## Table B: experiments 01, 02, 04 (per seed)", "",
            "| Condition | Living ticks per death | Worlds with a survivor | Deaths by violence | Global reward per world-day |",
            "| --- | --- | --- | --- | --- |"]
    groups = [("01 independent learners, α = 0 (20M)", "01", ["s0", "s1", "s2"]),
              ("02 shared policy, α = 0 (s0 20M, s1 10M)", "02", ["s0", "s1"]),
              ("04 shared policy, α = 1 (10M)", "04", ["alpha1_s0", "alpha1_s1"]),
              ("04 harmless strikes, α = 0 (10M)", "04", ["harmless_s0", "harmless_s1"])]
    for name, e, runs in groups:
        ms = [measures(e, r) for r in runs]
        j = lambda k, f: " / ".join(f(m[k]) for m in ms)
        out.append(f"| {name} | {j('living', lambda v: f'{v:,.0f}')} | {j('worlds', pct)} | "
                   f"{j('violence', pct)} | {j('global', lambda v: f'{v:.2f}')} |")
    out += ["", "References (living ticks per death): " +
            "; ".join(f"{k} {v:,.0f}" for k, v in refs.items()) + ".", "",
            "## Table C: 10M → 20M (each 20M run is its 10M run trained for another 10M)", "",
            "| Run | Living ticks per death | Worlds with a survivor | Deaths by thirst | Deaths by violence | Strikes per 1,000 |",
            "| --- | --- | --- | --- | --- | --- |"]
    arrow = lambda m10, m20, k, f: f"{f(m10[k])} → {f(m20[k])}"
    for a, runs in LONG_RUNS.items():
        pairs = [(measures(*BASE[r]), measures(e, r)) for e, r in runs if exists(e, r)]
        for (e, r), (m10, m20) in zip(runs, pairs):
            out.append(f"| α = {a:g}, seed {r.split('_s')[1][0]} | " + " | ".join(
                arrow(m10, m20, k, f) for k, f in [("living", lambda v: f"{v:,.0f}"), ("worlds", pct),
                                                   ("thirst", pct), ("violence", pct),
                                                   ("strikes", lambda v: f"{v:.2f}")]) + " |")
        avg = lambda i, k: st.mean(p[i][k] for p in pairs)
        lo, hi = min(p[1]["living"] for p in pairs), max(p[1]["living"] for p in pairs)
        out.append(f"| **α = {a:g}, mean** | **{avg(0, 'living'):,.0f} → {avg(1, 'living'):,.0f}** "
                   f"(20M range {lo:,.0f}–{hi:,.0f}) | {pct(avg(0, 'worlds'))} → {pct(avg(1, 'worlds'))} | "
                   f"{pct(avg(0, 'thirst'))} → {pct(avg(1, 'thirst'))} | "
                   f"{pct(avg(0, 'violence'))} → {pct(avg(1, 'violence'))} | "
                   f"{avg(0, 'strikes'):.2f} → {avg(1, 'strikes'):.2f} |")
    (OUT / "tables.md").write_text("\n".join(out) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    M = {a: [measures(e, r) for e, r in runs] for a, runs in ALPHA_RUNS.items()}
    refs = references()
    fig_survival(M, refs)
    fig_violence(M)
    fig_training()
    fig_causes(M)
    tables(M, refs)
    print("wrote", *sorted(p.name for p in FIG.glob("*.png")), "tables.md")


if __name__ == "__main__":
    main()
