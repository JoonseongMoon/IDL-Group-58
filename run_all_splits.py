"""The full run over all 45 outer splits, for after the code and settings are frozen (doc 16 gates 1 to 5).
Each split writes its own folder. A finished split (timing.json present) is skipped, so the run can resume.
Outer test sources stay sealed. score_sealed.py opens them once, at the end.
Development pool sources (dev_pool.json, doc 16 A11) are skipped as outer tests, because run_dev_pool.py already
ran them. They stay in training, weighting and validation for every confirmatory split. Pass --dev-pool none for
the fully nested design with all 45 outer splits.

The A8 ladder rung chosen before the run is passed as options (doc 16 A8 and A10)
  rung 2   --control-reps 5
  rung 3   --control-reps 5 --no-lgbm-controls
  rung 4   --control-reps 5 --no-lgbm-controls --inner-folds 3
Usage: python run_all_splits.py --data data --out runs/final --preset protocol --dev-pool dev_pool.json --cpu-workers 12"""
import argparse
import json
import os

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import describe, load_dev_pool
from cleanstudy.run_split import run_outer_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="protocol", choices=list(C.PRESETS))
    ap.add_argument("--dev-pool", default="dev_pool.json", help="development pool file, or 'none' for all 45 splits")
    ap.add_argument("--inner-folds", type=int, choices=[3, 5])
    ap.add_argument("--control-reps", type=int, choices=[5, 10])
    ap.add_argument("--no-lgbm-controls", action="store_true")
    ap.add_argument("--cpu-workers", type=int)
    ap.add_argument("--max-models-per-batch", type=int)
    ap.add_argument("--set", action="append", default=[], help='JSON override, e.g. --set \'{"tf32": true}\'')
    a = ap.parse_args()
    over = {k: v for k, v in {"inner_folds_run": a.inner_folds, "control_reps": a.control_reps,
                              "cpu_workers": a.cpu_workers, "max_models_per_batch": a.max_models_per_batch}.items() if v}
    if a.no_lgbm_controls:
        over["lgbm_controls"] = False
    for s in a.set:
        over.update(json.loads(s))
    cfg = C.get_config(a.preset, over)
    cfg["open_outer"] = False
    d, info = load_primary(a.data)
    st = source_table(d)
    dev = set()
    if a.dev_pool.lower() != "none":
        pool = load_dev_pool(a.dev_pool, st)
        dev = set(pool["group_ids"])
        print(describe(pool, st))
    for _, row in st.iterrows():
        if row.group_id in dev:
            continue
        out = os.path.join(a.out, row.group_id)
        if os.path.exists(os.path.join(out, "timing.json")):
            print(f"{row.group_id} done, skipping")
            continue
        run_outer_split(d, info, int(row.src), cfg, out)


if __name__ == "__main__":
    main()
