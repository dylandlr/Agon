# T-02  A run can only be resumed by the exact command that started it

| | |
|---|---|
| Stage | foundation |
| Fixes | C-7 |
| Depends on | — |
| Changes `code_version` | yes (`scripts/train_phase2.py`) |
| Size | small |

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

## Tests  (`tests/test_run_identity.py`, new; fold in `tests/test_lambda_guard.py`)

- Same args → same hash; changing each of `seed`, `imitation`, `hazard_coef`, `gae_lambda`,
  `retention_coef`, `world_model` changes it; changing `out`, `log_every`, `ticks` does not.
- `stale()` flags a run whose stored hash differs and names the differing key.
- A legacy run (no `args_hash`) is refused without `--allow-code-change`.
- `--print-args-hash` returns in under two seconds (it must not import JAX).

## Done when

All of `tests/test_lambda_guard.py`'s 13 cases still pass through the new path, and the new tests
pass.
