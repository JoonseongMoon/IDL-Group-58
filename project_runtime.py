"""Project the confirmatory runtime from one measured outer split and apply the A8 ladder (doc 16 A8 and A10).

Usage
  python project_runtime.py --data data --run5 runs/bench5 [--run3 runs/bench3] [--budget-hours 48]

The projection covers the outer splits still to run, the confirmatory sources (all sources minus dev_pool.json).
Pass --dev-pool none to project all 45.

Ladder, first rung that fits the budget wins (amended 21 October, doc 16 A10)
  1  run as specified, five inner folds, full panel
  2  C1 and C2 with five repetitions instead of ten (repetitions 0 to 4)
  3  as 2, and no LightGBM controls
  4  as 3, and three inner folds (folds 1 to 3)

Model stages scale with the number of development votes in each outer split. The duplicate check runs once.
Rungs 2 and 3 are estimated from the measured split by removing the share of control models in each stage,
which assumes a stage's time is proportional to its number of models. That holds closely for the tabular
panel and roughly for the batched MLPs, so the benchmark can be rerun with --set '{"control_reps": 5}' to
measure rung 2 directly when the decision is close. Without --run3, rung 4 is 3/5 of rung 3."""
import argparse
import json
import os

import pandas as pd

from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import load_dev_pool


def measured(run_dir, st, n_total, outer_rows=None):
    t = json.load(open(os.path.join(run_dir, "timing.json")))
    s = t["stages_seconds"]
    scale = sum((n_total - r) / t["dev_rows"] for r in (st.rows if outer_rows is None else outer_rows))
    tm = pd.read_csv(os.path.join(run_dir, "timing.csv"))
    if "n_control_models" not in tm.columns:
        tm["n_control_models"] = 0
    tm["n_control_models"] = tm.n_control_models.fillna(0)
    stage = tm.groupby("stage").agg(seconds=("seconds", "sum"), n=("n_models", "sum"), ctrl=("n_control_models", "sum"))
    stage["ctrl_share"] = stage.ctrl / stage.n.clip(lower=1)
    return {"s": s, "scale": scale, "stage": stage, "reps": t.get("control_reps", 10)}


def hours(m, keep_ctrl=1.0, lgbm_ctrl=True, fold_factor=1.0):
    """Model seconds after keeping a share of control models, scaled to the outer splits to run."""
    secs = m["s"].get("rules_and_controls", 0)
    for name, r in m["stage"].iterrows():
        ctrl = r.seconds * r.ctrl_share
        keep = 0.0 if (name == "tabular_lgbm" and not lgbm_ctrl) else keep_ctrl
        secs += (r.seconds - ctrl) + ctrl * keep
    return (secs * fold_factor * m["scale"] + m["s"].get("duplicate_check", 0)) / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run5", required=True)
    ap.add_argument("--run3")
    ap.add_argument("--budget-hours", type=float, default=48.0)
    ap.add_argument("--dev-pool", default="dev_pool.json", help="development pool file, or 'none' for all 45 splits")
    a = ap.parse_args()
    d, _ = load_primary(a.data)
    st = source_table(d)
    pool = None if a.dev_pool.lower() == "none" else load_dev_pool(a.dev_pool, st)
    outer = st[~st.group_id.isin(pool["group_ids"] if pool else [])]
    n_splits = len(outer)
    m5 = measured(a.run5, st, len(d), outer.rows)
    if m5["reps"] < 10:
        print(f"Warning: the measured run used {m5['reps']} control repetitions, not 10. Rung 1 is projected at that "
              f"count and rungs 2 to 4 assume at most five. Benchmark with the protocol preset for the A8 decision.")
    half = min(1.0, 5 / m5["reps"])
    rungs = [("1", "Run as specified. Five inner folds, full panel, ten control repetitions.", hours(m5)),
             ("2", "Five inner folds, C1 and C2 with five repetitions (0 to 4).", hours(m5, keep_ctrl=half)),
             ("3", "Five inner folds, five control repetitions, no LightGBM controls.", hours(m5, keep_ctrl=half, lgbm_ctrl=False))]
    if a.run3:
        m3 = measured(a.run3, st, len(d), outer.rows)
        h4, how4 = hours(m3, keep_ctrl=min(1.0, 5 / m3["reps"]), lgbm_ctrl=False), "measured"
    else:
        h4, how4 = rungs[2][2] * 3 / 5, "estimated as 3/5 of rung 3"
    rungs.append(("4", "Three inner folds (folds 1 to 3), five control repetitions, no LightGBM controls.", h4))
    print(f"One measured split: {m5['s']['total'] / 3600:.2f} h, stages {json.dumps({k: round(v) for k, v in m5['s'].items()})}")
    print(m5["stage"].round(3).to_string())
    for r, txt, h in rungs:
        print(f"Rung {r}: {h:.1f} h projected for {n_splits} splits. {txt}" + (f" ({how4})" if r == "4" else ""))
    b = a.budget_hours
    pick = next((r for r in rungs if r[2] <= b), None)
    choice = f"Rung {pick[0]}. {pick[1]}" if pick else "No rung fits the budget. Record the shortfall and decide before any outer test opens."
    print(f"A8 decision with a {b:.0f} hour budget: {choice}")
    json.dump({"rungs": [{"rung": r, "description": txt, "hours": h} for r, txt, h in rungs], "rung4_source": how4,
               "budget_hours": b, "n_splits": n_splits, "decision": choice},
              open(os.path.join(a.run5, "runtime_projection.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
