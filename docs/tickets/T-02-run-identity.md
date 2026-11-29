# T-02  A run can only be resumed by the exact command that started it

| | |
|---|---|
| Stage | foundation |
| Fixes | C-7 |
| Depends on | — |
| Changes `code_version` | yes (`scripts/train_phase2.py`) |
| Size | small |
| Status | **done 2026-11-28**, with four changes from the text below (see "What was built differently") |

## Why

`code_version` hashes code, not arguments. The staleness guard checks `gae_lambda` and
`hazard_coef` by name because each was caught separately. Every other flag — `--imitation`,
`--no-world-model`, `--seed`, `--retention-coef` — can still resume another condition's checkpoint
in a shared `--root` and report it as its own. The stage 1 matrix varies exactly those flags.

## Outcome

One rule instead of a growing list: a run directory belongs to one argument set.

## Steps

1. `scripts/train_phase2.py`: after `args = ap.parse_args()` compute
   ```python
   VOLATILE = {"out", "resume", "log_every", "ckpt_every", "ticks", "memory_report",
               "allow_code_change", "code_version", "args_hash"}
   ident = {k: v for k, v in sorted(vars(args).items()) if k not in VOLATILE}
   args.args_hash = hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:12]
   ```
   `ticks` is volatile on purpose: extending a run is legitimate.
2. In the `--resume` branch, next to the existing `code_version` check, compare
   `history.json["args"].get("args_hash")` with `args.args_hash`. On mismatch, exit and print the
   keys whose values differ (old → new). A run written before this ticket has no `args_hash`: accept
   it only with `--allow-code-change`.
3. `scripts/experiment.py`: replace the bodies of `lambda_of` / `hazard_of` and the two `elif`
   branches in `stale()` with one comparison. Build the command for each item as `do_item` does, ask
   the trainer for the hash it would compute (`train_phase2.py --print-args-hash <args>`, a new flag
   that prints the hash and exits before importing JAX), and compare it with the run's stored one.
4. Append one line per started run to `<root>/registry.jsonl`:
   `{"time", "kind", "design", "code_version", "args_hash", "argv"}`.
5. `docs/MEASUREMENT.md` §2: replace the two-argument explanation with the rule.

## What was built differently

1. **The hash lives in `lifesim/presets.py`** (`VOLATILE`, `identity`, `args_hash`, `args_diff`,
   `resume_refusal`), beside `code_version`, so the trainer and the harness share one definition
   and it can be tested without starting the trainer.
2. **`agent_chunk` is not part of a run's identity.** It computes the same gradients in smaller
   pieces. A run that ran out of memory has to be resumable with it.
3. **The trainer checks before it loads the simulation.** `--print-args-hash` and a refused
   `--resume` both answer in under a second; JAX is imported only after both.
4. **`--allow-code-change` never allows other arguments.** It admits a run from before the hash
   existed and nothing else.
5. **`tests/test_lambda_guard.py` is kept, not folded in.** A folder with no recorded identity is
   still checked on the two named arguments, and those tests pin that path.
6. `registry.jsonl` is written for the kinds that train through `do_item` (`validate`, `core`,
   `archetypes`, `showcase`). The continuous-world kinds do not register yet.
7. **A folder that holds only `history.json` is protected as well.** A run killed before its first
   checkpoint leaves nothing else, and another condition pointed there with `--resume` used to
   start from scratch and overwrite it. Found when the stage 1 smoke run was killed for memory and
   the next command, under other arguments, was not refused. Both the trainer and `stale()` now
   check any folder with a recorded identity, with or without weights.

## Tests  (`tests/test_run_identity.py`, new; fold in `tests/test_lambda_guard.py`)

- Same args → same hash; changing each of `seed`, `imitation`, `hazard_coef`, `gae_lambda`,
  `retention_coef`, `world_model` changes it; changing `out`, `log_every`, `ticks` does not.
- `stale()` flags a run whose stored hash differs and names the differing key.
- A legacy run (no `args_hash`) is refused without `--allow-code-change`.
- `--print-args-hash` returns in under two seconds (it must not import JAX).

## Done when

All of `tests/test_lambda_guard.py`'s 13 cases still pass through the new path, and the new tests
pass.
