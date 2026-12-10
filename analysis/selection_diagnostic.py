"""Exploratory evaluation selection diagnostic (docs/SELECTION_DIAGNOSTIC.md). Trains no model.

The sealed A0 MLP outer test predictions of the frozen confirmatory run are scored on all votes of each held out
source and on the votes each course rule would keep or remove. Primary diagnostic: the filter fitted on each
inner fold's training rows, applied to the test source. Secondary diagnostic (R6 and N2 only): the filter
refitted on the test source itself.

Run from the repository root. It reads runs/final_v1 and freeze.json and writes only to --out.
Usage: python analysis/selection_diagnostic.py --data data --freeze freeze.json --runs runs/final_v1 --out runs/selection_diag"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleanstudy.config import FIVE  # noqa: E402
from cleanstudy.data import load_primary, source_table  # noqa: E402
from cleanstudy.metrics import brier_rows, logloss_rows  # noqa: E402
from cleanstudy.rules import R6_VARS, _sd_outlier, complete_case, match_clusters  # noqa: E402
from cleanstudy.run_split import _seed  # noqa: E402
from cleanstudy.stats import bootstrap_ci  # noqa: E402

RULES = ["R0", "R6", "R5", "N2"]
USES_LABEL = {"R0": "no", "R6": "no", "R5": "yes, sensation (retrospective)", "N2": "yes, preference (retrospective)"}


def r6_keep(t, fitted):
    drop = np.zeros(len(t), dtype=bool)
    for v in R6_VARS:
        mu, sd = fitted[v]["mean"], fitted[v]["sd"]
        if mu is None or sd is None or not np.isfinite(mu) or not np.isfinite(sd) or sd == 0:
            continue
        x = t[v].astype(float)
        drop |= (x.notna() & ((x - mu).abs() > 3.0 * sd)).values
    return ~drop


def r6_refit_keep(t):
    drop = np.zeros(len(t), dtype=bool)
    for v in R6_VARS:
        o, _ = _sd_outlier(t[v].values)
        drop |= o
    return ~drop


def n2_fit(dp, seed):
    """The frozen N2 fit (cleanstudy.rules.apply_rule), keeping the scaler, the centres and the assignment."""
    cc = complete_case(dp)
    sub = dp.loc[cc, FIVE].astype(float)
    mu, sd = sub.mean(), sub.std().replace(0, 1.0)
    z = ((sub - mu) / sd).values
    labels = dp.y.values[cc]
    classes = np.unique(labels)
    k = len(classes)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
    cont = np.zeros((k, k), dtype=np.int64)
    for i in range(k):
        for j, c in enumerate(classes):
            cont[i, j] = np.sum((km.labels_ == i) & (labels == c))
    r, c, ok = match_clusters(cont)
    mapping = {int(i): int(classes[j]) for i, j in zip(r, c)}
    keep = np.zeros(len(dp), dtype=bool)
    keep[np.where(cc)[0]] = np.array([mapping[int(i)] for i in km.labels_]) == labels
    return {"mu": mu, "sd": sd, "km": km, "mapping": mapping, "nonzero": ok, "keep": keep,
            "kept_per_class": {str(int(classes[j])): int(cont[i, j]) for i, j in zip(r, c)}}


def n2_apply(fit, t):
    cc = complete_case(t)
    keep = np.zeros(len(t), dtype=bool)
    if cc.any():
        z = ((t.loc[cc, FIVE].astype(float) - fit["mu"]) / fit["sd"]).values
        cl = fit["km"].predict(z)
        keep[np.where(cc)[0]] = np.array([fit["mapping"][int(i)] for i in cl]) == t.y.values[cc]
    return keep


def n2_refit_keep(t, seed):
    cc = complete_case(t)
    labels = t.y.values[cc]
    if cc.sum() == 0 or cc.sum() < len(np.unique(labels)):
        return np.zeros(len(t), dtype=bool)  # no complete case vote to cluster, so nothing is kept
    return n2_fit(t.reset_index(drop=True), seed)["keep"]


def score_subsets(rows_b, rows_l, keeps):
    """rows_b, rows_l: per vote scores already averaged over seeds. keeps: list of bool masks (one per filter)."""
    out = {"coverage": float(np.mean([k.mean() for k in keeps])),
           "coverage_min": float(min(k.mean() for k in keeps)), "coverage_max": float(max(k.mean() for k in keeps)),
           "n_kept_mean": float(np.mean([k.sum() for k in keeps]))}
    for name, masks in (("kept", keeps), ("removed", [~k for k in keeps])):
        valid = [m for m in masks if m.any()]
        out[f"filters_with_{name}"] = len(valid)
        out[f"brier_{name}"] = float(np.mean([rows_b[m].mean() for m in valid])) if valid else np.nan
        out[f"logloss_{name}"] = float(np.mean([rows_l[m].mean() for m in valid])) if valid else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--freeze", default="freeze.json")
    ap.add_argument("--runs", default=os.path.join("runs", "final_v1"))
    ap.add_argument("--out", default=os.path.join("runs", "selection_diag"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.freeze))
    cfg = fz["config"]
    d, _ = load_primary(a.data)
    st = source_table(d)
    src_of = dict(zip(st.group_id, st.src))
    src = d.src.values
    rows, checks = [], []
    for g in fz["confirmatory_sources"]:
        folder = os.path.join(a.runs, g)
        outer = int(src_of[g])
        t = d[src == outer].reset_index(drop=True)
        y = t.y.values
        z = np.load(os.path.join(folder, "outer_test_sealed.npz"))
        keys = [f"mlp|A0|-|{j}" for j in range(cfg["main_seeds"])]
        assert all(z[k].shape == (len(t), 3) for k in keys), g
        rows_b = np.mean([brier_rows(z[k], y) for k in keys], axis=0)  # mean over seeds of per vote scores
        rows_l = np.mean([logloss_rows(z[k], y) for k in keys], axis=0)
        roles = json.load(open(os.path.join(folder, "split_roles.json")))["roles"]
        ret = pd.read_csv(os.path.join(folder, "retention_components.csv"))
        bys = pd.read_csv(os.path.join(folder, "retention_by_source.csv"))
        folds = sorted(int(k) for k in roles)
        keeps = {r: [] for r in RULES}
        for k in folds:
            keeps["R0"].append(complete_case(t))
            keeps["R5"].append((t.cls != 3).values)
            rr = ret[(ret.inner_fold == k)].set_index("rule")
            keeps["R6"].append(r6_keep(t, json.loads(rr.loc["R6", "fitted"])))
            pool_src = [src_of[x] for x in roles[str(k)]["train"] + roles[str(k)]["weight"]]
            dp = d.iloc[np.sort(np.where(np.isin(src, pool_src))[0])].reset_index(drop=True)
            fit = n2_fit(dp, _seed(cfg["seed"], outer, k - 1, "rule"))
            stored = json.loads(rr.loc["N2", "fitted"])
            by = pd.DataFrame({"src": dp.src.values, "rm": ~fit["keep"]}).groupby("src").rm.sum()
            sb = bys[(bys.inner_fold == k) & (bys.rule == "N2")].set_index("src").removed
            ok = {"pool_rows": len(dp) == int(rr.loc["N2", "pool_rows"]),
                  "total_removed": int((~fit["keep"]).sum()) == int(rr.loc["N2", "removed"]),
                  "kept_per_class": fit["kept_per_class"] == stored["kept_per_class"],
                  "assignment": {str(x): int(v) for x, v in fit["mapping"].items()} == stored["cluster_to_class"],
                  "removed_per_source": by.reindex(sb.index).fillna(-1).astype(int).equals(sb.astype(int)) and len(by) == len(sb)}
            checks.append({"outer_test": g, "inner_fold": k, **ok, "all_match": all(ok.values())})
            keeps["N2"].append(n2_apply(fit, t) if all(ok.values()) else None)
        base = {"group_id": g, "mgroup": t.mgroup.iloc[0], "n_votes": len(t), "brier_full": float(rows_b.mean()),
                "logloss_full": float(rows_l.mean())}
        for r in RULES:
            ks = [k for k in keeps[r] if k is not None]
            if not ks:
                continue
            rows.append({**base, "rule": r, "diagnostic": "primary", "n_filters": len(ks), **score_subsets(rows_b, rows_l, ks)})
        rows.append({**base, "rule": "R6", "diagnostic": "secondary_test_refit", "n_filters": 1,
                     **score_subsets(rows_b, rows_l, [r6_refit_keep(t)])})
        rows.append({**base, "rule": "N2", "diagnostic": "secondary_test_refit", "n_filters": 1,
                     **score_subsets(rows_b, rows_l, [n2_refit_keep(t, _seed(cfg["seed"], outer, "test_refit"))])})
        print(g, "done", flush=True)
    per = pd.DataFrame(rows)
    chk = pd.DataFrame(checks)
    per.to_csv(os.path.join(a.out, "selection_by_source.csv"), index=False)
    chk.to_csv(os.path.join(a.out, "n2_refit_check.csv"), index=False)

    full_all = per.drop_duplicates("group_id").brier_full
    summ = []
    for (r, diag), gdf in per.groupby(["rule", "diagnostic"], sort=False):
        row = {"rule": r, "diagnostic": diag, "uses_test_label": USES_LABEL[r], "sources": len(gdf),
               "mean_coverage": gdf.coverage.mean(), "min_source_coverage": gdf.coverage.min(),
               "brier_full_all_sources": full_all.mean()}
        for name in ("kept", "removed"):
            v = gdf[gdf[f"brier_{name}"].notna()]
            dd = (v[f"brier_{name}"] - v.brier_full).values
            dl = (v[f"logloss_{name}"] - v.logloss_full).values
            lo, hi = bootstrap_ci(dd) if len(dd) > 1 else (np.nan, np.nan)
            row.update({f"sources_with_{name}": len(v), f"brier_full_same_sources_{name}": v.brier_full.mean(),
                        f"brier_{name}": v[f"brier_{name}"].mean(), f"{name}_minus_full_brier": dd.mean() if len(dd) else np.nan,
                        f"{name}_minus_full_ci_low": lo, f"{name}_minus_full_ci_high": hi,
                        f"sources_{name}_better_than_full": int((dd < 0).sum()),
                        f"{name}_minus_full_logloss": dl.mean() if len(dl) else np.nan})
        both = gdf[gdf.brier_kept.notna() & gdf.brier_removed.notna()]
        row.update({"sources_with_both": len(both), "brier_full_both": both.brier_full.mean(),
                    "brier_kept_both": both.brier_kept.mean(), "brier_removed_both": both.brier_removed.mean()})
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out, "selection_summary.csv"), index=False)
    n_bad = int((~chk.all_match).sum())
    lines = ["# Exploratory evaluation selection diagnostic", "",
             "Exploratory, no test, pointwise source bootstrap intervals. Method in docs/SELECTION_DIAGNOSTIC.md. "
             "One fixed model (A0 MLP, frozen confirmatory predictions). Negative kept minus full means the kept "
             "votes score better (lower Brier) than all votes of the same sources.", "",
             f"N2 refit check: {len(chk) - n_bad} of {len(chk)} training filters reproduce the stored pool size, total removed, "
             f"kept per class, cluster to class assignment and removed votes per source. {n_bad} did not and were not used.", "",
             "Kept and removed scores may only be compared in the matched table, where full, kept and removed are averaged "
             "over the same sources (those with both a kept and a removed score). In the full table the kept and removed "
             "columns cover different sets of sources.", "",
             "## Matched sources (use this table to compare kept with removed)", "", "```",
             summ[["rule", "diagnostic", "sources_with_both", "brier_full_both", "brier_kept_both", "brier_removed_both"]]
             .round(5).to_string(index=False), "```", "", "## All columns", "",
             "```", summ.round(5).T.to_string(header=False), "```", ""]
    open(os.path.join(a.out, "selection_report.md"), "w").write("\n".join(lines))
    print(f"\nA0 MLP full Brier over {len(full_all)} sources: {full_all.mean():.5f}")
    print(f"N2 refit check: {len(chk) - n_bad}/{len(chk)} match")
    cols = ["rule", "diagnostic", "mean_coverage", "sources_with_kept", "brier_full_same_sources_kept", "brier_kept",
            "kept_minus_full_brier", "kept_minus_full_ci_low", "kept_minus_full_ci_high", "sources_kept_better_than_full",
            "sources_with_removed", "brier_removed", "removed_minus_full_brier"]
    print(summ[cols].round(4).to_string(index=False))
    print(summ[["rule", "diagnostic", "sources_with_both", "brier_full_both", "brier_kept_both", "brier_removed_both"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
