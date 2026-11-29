"""Does a run fit, and how fast does it go? Find out before starting it.

    python scripts/preflight.py --preset stage1 --worlds 8 16 32
    python scripts/preflight.py --preset stage1 --worlds 16 32 --agent-chunk 4 -- --no-sleep-learning

For each world count, smallest first, each in its own process so one failure cannot spoil the next:
  1. asks the trainer for XLA's memory estimate of one update (train_phase2.py --memory-report);
  2. compares it with the memory that is free on the device right now. This can only rule a run
     OUT: the estimate has been less than half of what a run really needed;
  3. if the estimate fits with headroom, runs a few real updates and times them, leaving both
     compilations out. Only a run that got through this is recommended.
It prints a table, a recommendation, and one JSON line to paste back.

Two runs died of memory six minutes in on a 12 GB card on 2026-11-23 because nobody did this.
Run it before anything longer than ten minutes. It trains nothing you keep.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = str(HERE / "train_phase2.py")
HEADROOM = 0.85           # a run may ask for at most this share of what is free
TARGETS = (1e8, 2e6)      # slot-steps: a full run, and one G0 screening run


# ------------------------------------------------------------------ pure decisions

def parse_memory_report(text):
    """The trainer's --memory-report line out of its output, or None if there is none."""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"temp_GiB"' in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def need_gib(report):
    return report["temp_GiB"] + report["arguments_GiB"] + report["output_GiB"]


def fits(need, free, headroom=HEADROOM):
    return need <= headroom * free


def steady_sps(stamped):
    """Slot-steps per second from the SECOND logged row to the last. `stamped` is [(time the row
    arrived, its cumulative agent_steps)]. The trainer compiles before the first update and again
    before the second, so the first interval is compilation too; its own agent_sps averages both
    in. Needs at least three rows."""
    rows = stamped[1:]
    if len(rows) < 2 or rows[-1][0] <= rows[0][0]:
        return None
    return (rows[-1][1] - rows[0][1]) / (rows[-1][0] - rows[0][0])


def duration(steps, sps):
    if not sps:
        return "—"
    s = steps / sps
    if s < 5400:
        return f"{round(s / 60):d} min"
    if s < 48 * 3600:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def recommend(rows):
    """The fastest world count among those that actually ran. An estimate that says "fits" is not
    enough: XLA has estimated 3.3 GiB for a run that was then killed with 7.2 GiB free."""
    timed = [r for r in rows if r["fits"] and r["sps"]]
    return max(timed, key=lambda r: r["sps"])["worlds"] if timed else None


def parse_gpu_memory(text):
    """'free, total' in MiB, as nvidia-smi prints with --format=csv,noheader,nounits."""
    free, total = (float(x) for x in text.strip().splitlines()[0].split(","))
    return {"free_gib": free / 1024, "total_gib": total / 1024}


def memory_warning(mem, holders):
    """What to say when much of the card is already taken, or None when it is not."""
    if mem["free_gib"] >= 0.75 * mem["total_gib"]:
        return None
    who = ("  Held by: " + "; ".join(holders) + ".") if holders else \
        "  Nothing on this side holds it; under WSL the rest is usually Windows itself (browser, desktop, games)."
    return (f"Only {mem['free_gib']:.1f} of {mem['total_gib']:.1f} GiB is free on the GPU.{who}\n"
            "  JAX reserves 75% of the card's TOTAL memory at start by default, which it cannot get here.\n"
            "  Close what you can, or run with XLA_PYTHON_CLIENT_PREALLOCATE=false so it takes memory as needed.\n"
            "  The table below is sized against what is free now.")


def table(rows, slots):
    head = ["worlds", "XLA estimate GiB", "free GiB", "ran", "slot-steps/s", "per brain/s", "1e8 takes", "2e6 takes"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        if r["fits"] is None:
            verdict = "estimate failed"
        elif r["fits"]:
            verdict = "yes" if r["sps"] else "not timed (estimate fits)"
        else:
            verdict = "does not fit" if not r["error"] else "ran out of memory"
        need = "—" if r["need_gib"] is None else f"{r['need_gib']:.1f}"
        sps = "—" if not r["sps"] else f"{r['sps']:,.0f}"
        per = "—" if not r["sps"] else f"{r['sps'] / slots:,.0f}"
        out.append("| " + " | ".join([str(r["worlds"]), need, f"{r['free_gib']:.1f}", verdict, sps, per,
                                      duration(TARGETS[0], r["sps"]), duration(TARGETS[1], r["sps"])]) + " |")
    return "\n".join(out)


def paste_line(preset, mem, rows, slots, code_version=None, extra=()):
    return json.dumps({"preflight": 1, "preset": preset, "slots": slots, "code_version": code_version,
                       "device": mem.get("device"), "free_gib": round(mem["free_gib"], 2),
                       "total_gib": round(mem["total_gib"], 2), "extra": list(extra),
                       "recommended_worlds": recommend(rows),
                       "rows": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]})


# ------------------------------------------------------------------ one world count

def _cmd(worlds, preset, agent_chunk, extra):
    return [sys.executable, TRAIN, "--preset", preset, "--worlds", str(worlds),
            *(["--agent-chunk", str(agent_chunk)] if agent_chunk else []), *extra]


def size_one(worlds, preset, free_gib, run_once, run_timed, updates=5, agent_chunk=0, extra=(), steps=128, slots=8,
             workdir=None):
    """One row of the table. `run_once(cmd) -> (returncode, stdout, stderr)` and
    `run_timed(cmd) -> (returncode, [(time, agent_steps)], stderr)` start the trainer; they are
    arguments so the decisions here can be tested without one."""
    row = {"worlds": worlds, "need_gib": None, "free_gib": free_gib, "fits": None, "sps": None, "error": None}
    base = _cmd(worlds, preset, agent_chunk, list(extra))
    out = str(Path(workdir or tempfile.gettempdir()) / f"preflight_w{worlds}")
    rc, stdout, stderr = run_once(base + ["--ticks", str(steps), "--out", out, "--probe-every", "0", "--memory-report"])
    report = parse_memory_report(stdout)
    if rc != 0 or report is None:
        row["error"] = (stderr or stdout or "no memory report in the trainer's output").strip()[-400:]
        return row
    row["need_gib"] = need_gib(report)
    row["fits"] = fits(row["need_gib"], free_gib)
    if not row["fits"]:
        return row
    rc, stamped, stderr = run_timed(base + ["--ticks", str(steps * updates), "--out", out, "--probe-every", "0",
                                            "--log-every", "1", "--ckpt-every", "1000000"])
    row["sps"] = steady_sps(stamped)
    if rc != 0:
        row["fits"], row["sps"] = False, None
        if rc in (-9, 137) and not (stderr or "").strip():
            # The out-of-memory killer leaves no message: the process is just gone, with signal 9.
            row["error"] = "killed by the system (signal 9), which is what running out of memory looks like"
        else:
            row["error"] = (stderr or f"the trainer exited with code {rc}").strip()[-400:]
    return row


# ------------------------------------------------------------------ talking to the machine

def _env():
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE.parent), os.environ.get("PYTHONPATH")]))}


def run_once(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env=_env())
    return p.returncode, p.stdout, p.stderr


def run_timed(cmd):
    """Run the trainer and note when each logged row arrives."""
    err = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=_env())
    stamped = []
    for line in proc.stdout:
        if line.startswith("{") and '"agent_steps"' in line:
            try:
                stamped.append((time.time(), json.loads(line)["agent_steps"]))
            except (json.JSONDecodeError, KeyError):
                pass
    rc = proc.wait()
    err.seek(0)
    return rc, stamped, err.read()


def device_memory():
    """Free and total memory of the device the trainer will use, and what else is holding it."""
    smi = shutil.which("nvidia-smi")
    if smi and os.environ.get("JAX_PLATFORMS", "") != "cpu":
        q = lambda *a: subprocess.run([smi, *a], capture_output=True, text=True).stdout
        try:
            mem = parse_gpu_memory(q("--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"))
            mem["device"] = q("--query-gpu=name", "--format=csv,noheader").strip().splitlines()[0]
            apps = q("--query-compute-apps=process_name,used_memory", "--format=csv,noheader").strip().splitlines()
            return mem, [a.replace(",", "") for a in apps if a.strip()]
        except (ValueError, IndexError):
            pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"free_gib": vm.available / 2 ** 30, "total_gib": vm.total / 2 ** 30, "device": "cpu (system RAM)"}, []
    except ImportError:
        pages, size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * size
        return {"free_gib": pages * size / 2 ** 30, "total_gib": total / 2 ** 30, "device": "cpu (system RAM)"}, []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="stage1")
    ap.add_argument("--worlds", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--agent-chunk", type=int, default=0, help="passed to the trainer: brains per chunk in the update")
    ap.add_argument("--updates", type=int, default=5,
                    help="real updates to run for each world count that fits; the first two include "
                         "compilation and are not timed, so at least 3")
    ap.add_argument("extra", nargs="*", help="after --, flags passed to the trainer as they are")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE.parent))
    from lifesim.presets import PRESETS, code_version
    preset = PRESETS[args.preset]
    slots, steps = preset["agents"], preset["steps"]

    mem, holders = device_memory()
    print(f"device: {mem['device']}   free {mem['free_gib']:.1f} of {mem['total_gib']:.1f} GiB   "
          f"preset {args.preset} ({slots} slots, {steps}-tick rollouts)   code {code_version()}", flush=True)
    if (w := memory_warning(mem, holders)):
        print(w, flush=True)

    rows, work = [], tempfile.mkdtemp(prefix="agon_preflight_")
    try:
        for worlds in sorted(args.worlds):
            print(f"  {worlds} worlds: estimating ...", flush=True)
            row = size_one(worlds, args.preset, mem["free_gib"], run_once, run_timed, updates=args.updates,
                           agent_chunk=args.agent_chunk, extra=args.extra, steps=steps, slots=slots, workdir=work)
            rows.append(row)
            if row["error"]:
                print(f"    {row['error'].splitlines()[-1][:200]}", flush=True)
            if row["fits"] is False:
                print(f"    {worlds} worlds did not run; larger counts will not either, stopping here", flush=True)
                break
    finally:
        shutil.rmtree(work, ignore_errors=True)

    print("\n" + table(rows, slots))
    best = recommend(rows)
    print(f"\nRecommended: --worlds {best}" + (f" --agent-chunk {args.agent_chunk}" if args.agent_chunk else "")
          if best else "\nNothing fits. Try --agent-chunk 4 (then 2, then 1): the same gradients in smaller pieces.")
    print("\nPaste this line back:\n" + paste_line(args.preset, mem, rows, slots, code_version(), args.extra))


if __name__ == "__main__":
    main()
