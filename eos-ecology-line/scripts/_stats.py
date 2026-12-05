"""The statistic, the interval and the window that every reported number goes through.

Lives in scripts/ so that it never changes `code_version`. Rules are in docs/PROTOCOL.md.

  iqm      interquartile mean: the mean of the middle half of the seeds. Less swayed by one lucky
           or unlucky seed than the mean, less wasteful than the median.
  boot_ci  percentile bootstrap interval over the seed axis. Agarwal et al. 2021 report it is good
           "for as few as N=10 runs" and under-covers at 3. Treat a 3-seed interval as a screen.
  window   one history.json field averaged over a share of a run's updates.
"""
import numpy as np


def _trimmed_rows(x):
    """(..., n) -> the middle half of each row, sorted. A quarter of n is rounded down, so with
    fewer than four values nothing is dropped."""
    x = np.sort(np.asarray(x, np.float64), axis=-1)
    cut = x.shape[-1] // 4
    return x[..., cut:x.shape[-1] - cut]


def iqm(x):
    """Interquartile mean (25% trimmed mean) of a 1-d sample."""
    return float(_trimmed_rows(x).mean())


def boot_ci(x, stat=iqm, n=10_000, level=0.95, seed=0):
    """(low, high): percentile bootstrap interval of `stat` over the sample, resampling seeds
    with replacement. Deterministic for a given `seed`."""
    x = np.asarray(x, np.float64)
    if x.size == 0:
        raise ValueError("no values to bootstrap")
    if np.ptp(x) == 0:                       # a constant has no spread to estimate
        return float(x[0]), float(x[0])
    draws = x[np.random.default_rng(seed).integers(0, x.size, (n, x.size))]
    stats = _trimmed_rows(draws).mean(-1) if stat is iqm else np.array([stat(d) for d in draws])
    lo, hi = np.percentile(stats, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def dig(row, key):
    """row["a"]["b"] for key "a.b"; None when any part is missing or not a number."""
    for part in key.split("."):
        if not isinstance(row, dict) or part not in row:
            return None
        row = row[part]
    return float(row) if isinstance(row, (int, float)) and not isinstance(row, bool) else None


def window(rows, key, share=(0.8, 1.0)):
    """Mean of `key` over the updates between two shares of the run, e.g. (0.8, 1.0) is the last
    fifth. Rows without the key are skipped; None when no row in the window has it."""
    n = len(rows)
    a, b = int(np.floor(round(share[0] * n, 9))), int(np.ceil(round(share[1] * n, 9)))   # 0.8 * 10 is 8.000000000000002
    vals = [v for v in (dig(r, key) for r in rows[a:max(b, a + 1)]) if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None
