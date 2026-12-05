"""Turn a folder of runs into one table, with an interval wherever there are seeds to give one.

    python scripts/ablation_table.py --root runs/g0 --kind g0_imitation --baseline imit_default \
        --metrics probe.thirst_dP value.unshaped_ev survival_score_per_world_day --out table.md

Reads <root>/<kind>/<design>[_s<seed>]/history.json. Runs whose folder names differ only in a
trailing _s<seed> are the seeds of one design.

What it will not do: print a single-seed number as if it were a result. One seed is labelled
"single seed"; two get a mean and "no interval"; three or more get the interquartile mean and a
95% bootstrap interval over seeds (scripts/_stats.py, docs/PROTOCOL.md). Three seeds screen, five
decide a gate, ten before a number is written up.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _stats import boot_ci, iqm, window  # noqa: E402

WINDOWS = (("first tenth", (0.0, 0.1)), ("middle", (0.45, 0.55)), ("last fifth", (0.8, 1.0)))
DEFAULT_METRICS = ["probe.thirst_dP", "probe.hunger_dP", "value.death_auc_gain_far", "value.dying_steps_far",
                   "value.death_auc_gain",
                   "survival_score_per_world_day", "entropy_live", "probe.entropy", "value.explained_variance",
                   "value.unshaped_ev", "imitation_loss", "watched_fraction_live", "learned_share",
                   "world_model.trust_in_ideas", "per_output.action.approx_kl", "agent_sps"]
# Fields that read wrong unless you know how they are averaged (docs/REVIEW.md 2.7 and 2.9).
MISLEADING = {
    "entropy": "a mean over all brains with absent brains as zero: it tracks how many are alive. "
               "Use entropy_live or probe.entropy.",
    "entropy_coef": "averaged like entropy, absent brains as zero. Use entropy_coef_live.",
    "watched_fraction": "counted over every slot and step, empty ones included, so absent brains "
                        "dilute it. Use watched_fraction_live.",
    "mean_age_at_death": "averages only the agents who died in the window, so it rises through a "
                         "run without anyone surviving better. Use the share alive at a fixed day.",
    "value.explained_variance": "not a verdict on the critic by itself: read it beside value.unshaped_ev "
                                "(low/high = untrained, high/low = learned the shaping term only).",
    "value.unshaped_ev": "an UNTRAINED critic scores high on this. Read it beside "
                         "value.explained_variance, never alone.",
    "value.death_auc_gain_far": "the figure to judge the critic on, but each row rests on that row's "
                                "value.dying_steps_far: a mean over rows with few deaths is noisy.",
    "value.death_auc_gain": "one day ahead, where felt well-being alone already ranks at about 0.91. "
                            "Little room for the critic; judge it on value.death_auc_gain_far.",
}


def split_seed(name):
    """'a0.5_f1.0_s2' -> ('a0.5_f1.0', 2); 'caveman' -> ('caveman', None)."""
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def collect(root, kind):
    """{design: {seed: rows}} for every run folder under <root>/<kind> that has a history.json."""
    base = Path(root) / kind
    runs = {}
    for h in sorted(base.glob("*/history.json")):
        design, seed = split_seed(h.parent.name)
        try:
            rows = json.loads(h.read_text()).get("history", [])
        except json.JSONDecodeError:
            print(f"skipped {h}: not valid JSON (a run killed mid-write?)", file=sys.stderr)
            continue
        runs.setdefault(design, {})[seed] = rows
    if not runs:
        raise SystemExit(f"No runs found: expected {base}/<design>/history.json")
    return runs


def _per_seed(by_seed, metric, share):
    """{seed: value} for the seeds that logged the metric inside the window."""
    out = {s: window(rows, metric, share) for s, rows in by_seed.items()}
    return {s: v for s, v in out.items() if v is not None}


def _cell(vals, signed=False, interval=True):
    """One table cell from the per-seed values."""
    f = (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    v = np.array(list(vals), np.float64)
    if v.size == 0:
        return "not logged"
    if v.size == 1:
        return f"{f(v[0])} single seed"
    if v.size == 2:
        return f"{f(v.mean())} (2 seeds, no interval)"
    if not interval:
        return f(iqm(v))
    lo, hi = boot_ci(v)
    return f"{f(iqm(v))} [{f(lo)}, {f(hi)}]"


def _difference(mine, base):
    """Difference from the baseline in the last fifth: paired by seed when the seeds match."""
    shared = sorted(set(mine) & set(base), key=lambda s: (s is None, s))
    if not mine or not base:
        return "not logged"
    if len(shared) == len(mine) == len(base):
        return _cell([mine[s] - base[s] for s in shared], signed=True)
    d = iqm(list(mine.values())) - iqm(list(base.values()))
    return f"{d:+.3f} (seeds differ, unpaired, no interval)"


def table(root, kind, metrics=None, baseline=None):
    """The markdown table as one string."""
    metrics = list(metrics or DEFAULT_METRICS)
    runs = collect(root, kind)
    if baseline is not None and baseline not in runs:
        raise SystemExit(f"--baseline {baseline} is not among the designs found: {', '.join(sorted(runs))}")
    out = [f"Runs under `{Path(root) / kind}`. Interquartile mean over seeds, 95% bootstrap interval "
           f"on the last fifth of updates. Three seeds screen; five decide a gate; ten before write-up.", ""]
    for m in metrics:
        if m in MISLEADING:
            out.append(f"- `{m}`: {MISLEADING[m]}")
    if any(m in MISLEADING for m in metrics):
        out.append("")
    head = ["design", "metric", "seeds"] + [w for w, _ in WINDOWS]
    if baseline is not None:
        head.append(f"last fifth minus `{baseline}`")
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    order = ([baseline] if baseline is not None else []) + sorted(d for d in runs if d != baseline)
    for m in metrics:
        base_last = _per_seed(runs[baseline], m, WINDOWS[-1][1]) if baseline is not None else None
        for d in order:
            cells = [d, f"`{m}`", str(len(runs[d]))]
            for i, (_, share) in enumerate(WINDOWS):
                cells.append(_cell(_per_seed(runs[d], m, share).values(), interval=(i == len(WINDOWS) - 1)))
            if baseline is not None:
                cells.append("—" if d == baseline else _difference(_per_seed(runs[d], m, WINDOWS[-1][1]), base_last))
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the experiment root (the folder that holds <kind>/)")
    ap.add_argument("--kind", default="validate", help="the sub-folder of runs to tabulate")
    ap.add_argument("--metrics", nargs="+", default=None, help="history.json fields; dotted for nested ones")
    ap.add_argument("--baseline", default=None, help="design to subtract, paired by seed where seeds match")
    ap.add_argument("--out", default=None, help="also write the table to this file")
    args = ap.parse_args()
    text = table(args.root, args.kind, args.metrics, args.baseline)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
