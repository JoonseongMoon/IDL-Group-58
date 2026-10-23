"""Non predictive audit over all 45 outer splits (doc 16 A10). No model is trained and no outer test is opened.

1. Inner group balance for the v1 scheme (F, P, S and size) and the v2 scheme (F, P, S crossed with the
   cooling label, residual balancing), per outer split.
2. For v2, every rule in every inner fold on that fold's training rows, with kept class counts, failures and
   whether N2 found a cluster to class assignment with no zero cell. C1 and C2 support per repetition.

Usage: python audit_splits.py --data data --out runs/audit"""
import argparse
import os
import time

import pandas as pd

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.run_split import build_fold
from cleanstudy.splits import fold_roles, group_balance, inner_groups, verify_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-rules", action="store_true", help="balance only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, _ = load_primary(a.data)
    st = source_table(d)
    gid = dict(zip(st.src, st.group_id))
    cfg = C.get_config("protocol")
    st[["group_id", "publication", "rows", "mgroup", "cooling", "nv_rows"]].to_csv(
        os.path.join(a.out, "source_cooling_labels.csv"), index=False)

    bal, summ = [], []
    for scheme in ["v1", "v2"]:
        for o in st.src:
            g = inner_groups(st, o, cfg["seed"], scheme=scheme)
            verify_split(g, {k: fold_roles(g, k) for k in range(5)}, o, st.src.tolist())
            gb = group_balance(g, st)
            for i, row in enumerate(gb):
                bal.append({"scheme": scheme, "outer_test": gid[o], "group": f"G{i + 1}", **row})
            df = pd.DataFrame(gb)
            rng = lambda c: int(df[c].max() - df[c].min())
            summ.append({"scheme": scheme, "outer_test": gid[o], "sources_range": rng("sources"),
                         **{f"{c}_range": rng(f"n_{c}") for c in ["F", "P", "S", "NV", "mixed", "AC"]},
                         "rows_ratio": round(df.rows.max() / df.rows.min(), 2),
                         "nv_vote_share_range": round(df.nv_vote_share.max() - df.nv_vote_share.min(), 3)})
    pd.DataFrame(bal).to_csv(os.path.join(a.out, "group_balance.csv"), index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(os.path.join(a.out, "group_balance_by_split.csv"), index=False)
    agg = sm.drop(columns="outer_test").groupby("scheme").agg(["max", "mean"]).round(2)
    agg.to_csv(os.path.join(a.out, "group_balance_summary.csv"))
    print("Inner group balance over 45 outer splits (range across the five groups)\n", agg.T.to_string())
    if a.no_rules:
        return

    RET, SUP = [], []
    t0 = time.time()
    noop = lambda m: None
    for n, o in enumerate(st.src):
        g = inner_groups(st, o, cfg["seed"], scheme="v2")
        for k in range(5):
            _, _, ret, _, _, sup = build_fold(d, fold_roles(g, k), k, cfg, o, noop)
            for r in ret + sup:
                r["outer_test"] = gid[o]
            RET += ret
            SUP += sup
        if (n + 1) % 5 == 0:
            print(f"  {n + 1}/45 outer splits, {time.time() - t0:.0f}s", flush=True)
    ret = pd.DataFrame(RET).drop(columns=["fitted"])
    sup = pd.DataFrame(SUP)
    ret.to_csv(os.path.join(a.out, "retention_all_folds.csv"), index=False)
    sup.to_csv(os.path.join(a.out, "class_support_all_folds.csv"), index=False)

    rs = ret.groupby("rule").agg(components=("removed", "size"), removed_pct_min=("removed_pct", "min"),
                                 removed_pct_max=("removed_pct", "max"), min_kept_class=("min_kept_class", "min"),
                                 median_min_kept_class=("min_kept_class", "median"),
                                 under_20=("min_kept_class", lambda v: int((v < 20).sum())),
                                 failed=("failed_classes", lambda v: int((v.fillna("") != "").sum())),
                                 zero_cell_assignment=("nonzero_assignment", lambda v: int((v == False).sum())))
    rs.to_csv(os.path.join(a.out, "retention_summary.csv"))
    cs = sup[sup.arm.isin(["RULE", "C1", "C2"])].groupby(["arm", "rule"]).agg(
        components=("min_class", "size"), min_class=("min_class", "min"),
        under_20=("min_class", lambda v: int((v < 20).sum())), failed=("failed", "sum"))
    cs.to_csv(os.path.join(a.out, "class_support_summary.csv"))
    print("\nRules on training rows, 45 outer splits x 5 inner folds\n", rs.to_string())
    print("\nCourse rule and control support\n", cs.to_string())
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
