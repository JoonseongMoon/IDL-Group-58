"""Write freeze.json, the record of what the confirmatory run must be (doc 16 A12).

Run it once, after the runtime benchmark has chosen the A8 rung and the margins are agreed, from a clean,
committed working tree. Then commit freeze.json, tag the commit and cite the sha256 this script prints in the
preregistration. run_all_splits.py and score_sealed.py both read freeze.json and refuse to run if the code differs.

freeze.json holds
  config                 the confirmatory configuration, the chosen rung applied, and its hash
  code                   the code hash, the hash of every file, the git commit and whether the tree was clean
  data                   the pinned DB II file hashes and the cohort counts
  dev_pool               the development pool file, its hash and the group ids it removes from outer testing
  confirmatory_sources   the outer test sources the scorer requires, every one of them
  expected_ensembles     the sealed keys every confirmatory split must hold
  analysis               delta, m_B, m_L, the minimum strong sensation and vote counts, permutations

Usage
  python freeze.py --data data --dev-pool dev_pool.json --out freeze.json            rung 1
  python freeze.py --data data --out freeze.json --control-reps 5                     rung 2
  python freeze.py --data data --out freeze.json --control-reps 5 --no-lgbm-controls  rung 3"""
import argparse
import hashlib
import json
import os

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import describe, load_dev_pool
from cleanstudy.provenance import code_hash, config_hash, expected_ensembles, git_info, result_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="freeze.json")
    ap.add_argument("--preset", default="protocol", choices=list(C.PRESETS))
    ap.add_argument("--dev-pool", default="dev_pool.json", help="development pool file, or 'none' for all 45 splits")
    ap.add_argument("--inner-folds", type=int, choices=[3, 5])
    ap.add_argument("--control-reps", type=int, choices=[5, 10])
    ap.add_argument("--no-lgbm-controls", action="store_true")
    ap.add_argument("--max-models-per-batch", type=int, help="changes batch composition, so it is part of the freeze")
    ap.add_argument("--set", action="append", default=[], help='JSON override, e.g. --set \'{"tf32": true}\'')
    ap.add_argument("--delta", type=float, default=0.010)
    ap.add_argument("--m-B", type=float, default=0.005)
    ap.add_argument("--m-L", type=float, default=0.010)
    ap.add_argument("--min-strong", type=int, default=30)
    ap.add_argument("--min-votes", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--allow-dirty", action="store_true", help="for tests only. A real freeze needs a clean tree")
    a = ap.parse_args()

    git = git_info()
    if git["dirty"] is None and not a.allow_dirty:
        raise SystemExit("git could not report whether the working tree is clean (git status failed). Run freeze.py "
                         "from a normal git checkout, such as the repository folder on your own machine.")
    if git["dirty"] is not False and not a.allow_dirty:
        raise SystemExit("The working tree has uncommitted or untracked changes. Commit them first, so the frozen "
                         "code matches a commit:\n  " + "\n  ".join(git["changed_files"]))
    if git["commit"] == "unknown" and not a.allow_dirty:
        raise SystemExit("No git commit found. Freeze from a git checkout.")
    over = {k: v for k, v in {"inner_folds_run": a.inner_folds, "control_reps": a.control_reps,
                              "max_models_per_batch": a.max_models_per_batch}.items() if v}
    if a.no_lgbm_controls:
        over["lgbm_controls"] = False
    for s in a.set:
        over.update(json.loads(s))
    cfg = C.get_config(a.preset, over)
    cfg["open_outer"] = False

    d, info = load_primary(a.data)
    st = source_table(d)
    pool = None if a.dev_pool.lower() == "none" else load_dev_pool(a.dev_pool, st)
    dev = set(pool["group_ids"]) if pool else set()
    conf = [g for g in st.group_id if g not in dev]
    total, per_file = code_hash()
    out = {
        "frozen": True,
        "config": result_config(cfg), "config_sha256": config_hash(cfg), "preset": a.preset,
        "code": {"sha256": total, "files": per_file, "git_commit": git["commit"], "git_dirty": git["dirty"]},
        "data": info,
        "dev_pool": {"group_ids": sorted(dev), "sha256": pool["sha256"] if pool else None,
                     "note": pool["note"] if pool else "none, fully nested"},
        "confirmatory_sources": conf,
        "expected_ensembles": expected_ensembles(cfg),
        "analysis": {"delta": a.delta, "m_B": a.m_B, "m_L": a.m_L, "min_strong": a.min_strong,
                     "min_votes": a.min_votes, "n_perm": a.n_perm},
    }
    raw = json.dumps(out, indent=2, sort_keys=True, default=str).encode()
    open(a.out, "wb").write(raw)
    print(describe(pool, st) if pool else f"No development pool, {len(conf)} confirmatory sources")
    print(f"{len(out['expected_ensembles'])} sealed ensembles per split, {len(conf)} confirmatory splits")
    print(f"config {out['config_sha256']}\ncode   {total} (commit {git['commit']}, dirty {git['dirty']})")
    print(f"Wrote {os.path.abspath(a.out)}, sha256 {hashlib.sha256(raw).hexdigest()}. Commit it, tag the commit and "
          f"cite this hash in the preregistration.")


if __name__ == "__main__":
    main()
