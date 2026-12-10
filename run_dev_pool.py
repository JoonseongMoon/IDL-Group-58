"""Midterm stage. One complete outer split per development source (doc 16 sections 5 and A11).

Each development source is held out in turn and the other 44 sources train, weight and validate exactly as in
a confirmatory split, so the results are what the frozen pipeline would produce for those sources. Outer
predictions are sealed as usual. score_dev_pool.py then opens them, and only them.

Usage
  python run_dev_pool.py --data data --dev-pool dev_pool.json --out runs/dev --preset dev_fast --cpu-workers 12
  python run_dev_pool.py ... --only G01            one development source, for a quick check
A finished source (timing.json present) is skipped, so the run can resume. The run stops if the output folder holds
a finished source from another configuration or other code (A12), so a changed setup needs a new folder."""
import argparse
import json
import os
import shutil

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import describe, load_dev_pool
from cleanstudy.provenance import check_resume
from cleanstudy.run_split import run_outer_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev-pool", default="dev_pool.json")
    ap.add_argument("--out", default=os.path.join("runs", "dev"))
    ap.add_argument("--preset", default="dev_fast", choices=list(C.PRESETS))
    ap.add_argument("--only", nargs="*", help="run only these development group ids")
    ap.add_argument("--device")
    ap.add_argument("--cpu-workers", type=int)
    ap.add_argument("--max-models-per-batch", type=int)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--no-tabular", action="store_true")
    ap.add_argument("--set", action="append", default=[], help='JSON override, e.g. --set \'{"control_reps": 5}\'')
    a = ap.parse_args()
    over = {}
    for s in a.set:
        over.update(json.loads(s))
    for k, v in {"device": a.device, "cpu_workers": a.cpu_workers, "max_models_per_batch": a.max_models_per_batch}.items():
        if v:
            over[k] = v
    if a.tf32:
        over["tf32"] = True
    if a.no_tabular:
        over["tabular_models"] = []
    cfg = C.get_config(a.preset, over)
    cfg["open_outer"] = False
    d, info = load_primary(a.data)
    st = source_table(d)
    pool = load_dev_pool(a.dev_pool, st)
    print(describe(pool, st))
    if pool["n_drawn"] != 8:
        print(f"Warning: the pool lists {pool['n_drawn']} drawn sources, the plan has 8")
    check_resume(a.out, cfg)
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(a.dev_pool, os.path.join(a.out, "dev_pool_used.json"))
    gid = dict(zip(st.src, st.group_id))
    todo = [s for s in pool["src"] if not a.only or gid[s] in a.only]
    if a.only and len(todo) != len(a.only):
        raise SystemExit(f"--only names a source outside the development pool: {sorted(set(a.only) - {gid[s] for s in todo})}")
    for s in todo:
        out = os.path.join(a.out, gid[s])
        if os.path.exists(os.path.join(out, "timing.json")):
            print(f"{gid[s]} done, skipping")
            continue
        run_outer_split(d, info, s, cfg, out)


if __name__ == "__main__":
    main()
