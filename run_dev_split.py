"""Run one complete outer split of the nested design and write the development logs.

Examples
  python run_dev_split.py --data data --out runs/smoke --preset smoke
  python run_dev_split.py --data data --out runs/bench5 --preset protocol            # median sized source held out
  python run_dev_split.py --data data --out runs/bench3 --preset protocol --inner-folds 3

The outer test source is predicted but never scored unless --open-outer is given (doc 16 A9)."""
import argparse
import json

from cleanstudy import config as C
from cleanstudy.data import load_primary, median_source, source_table
from cleanstudy.run_split import run_outer_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the two DB II v2.1.0 files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="protocol", choices=list(C.PRESETS))
    ap.add_argument("--outer", default="median", help="group id such as G23, or 'median'")
    ap.add_argument("--inner-folds", type=int, choices=[3, 5])
    ap.add_argument("--device", help="auto, cuda or cpu")
    ap.add_argument("--cpu-workers", type=int)
    ap.add_argument("--max-models-per-batch", type=int)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--no-tabular", action="store_true")
    ap.add_argument("--open-outer", action="store_true", help="score the outer test source. Never for a confirmatory source")
    ap.add_argument("--set", action="append", default=[], help='JSON override, e.g. --set \'{"control_reps": 5}\'')
    a = ap.parse_args()

    over = {}
    for s in a.set:
        over.update(json.loads(s))
    if a.inner_folds:
        over["inner_folds_run"] = a.inner_folds
    if a.device:
        over["device"] = a.device
    if a.cpu_workers:
        over["cpu_workers"] = a.cpu_workers
    if a.max_models_per_batch:
        over["max_models_per_batch"] = a.max_models_per_batch
    if a.tf32:
        over["tf32"] = True
    if a.no_tabular:
        over["tabular_models"] = []
    if a.open_outer:
        over["open_outer"] = True
    cfg = C.get_config(a.preset, over)

    d, info = load_primary(a.data)
    st = source_table(d)
    if a.outer == "median":
        outer = median_source(d)
    else:
        outer = int(st.loc[st.group_id == a.outer, "src"].iloc[0])
    print(f"Primary cohort {info['rows']} votes, {info['sources']} sources, groups {info['mgroup_sources']}")
    run_outer_split(d, info, outer, cfg, a.out)


if __name__ == "__main__":
    main()
