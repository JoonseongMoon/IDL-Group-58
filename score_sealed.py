"""Open the sealed outer test predictions once and run the confirmatory analysis (doc 16 sections 1, 8, 14).
Only for the frozen full run over the confirmatory sources. It refuses to run without --confirm-frozen.

Confirmatory sources are all primary sources minus the development pool (dev_pool.json, doc 16 A11). A sealed
folder whose outer test is a development source is skipped, never scored here (score_dev_pool.py scores those).

Per source, an arm's score is the mean over its runs of each run's ensemble score (A2).
H1a  A0 minus rule, two sided sign-flip, Holm over the four course rules, plus the equivalence test within
     +-delta (two one sided sign-flip tests, Holm separately), so a precise null is reported as
     "no meaningful difference" (A11)
H1b  C2 minus rule, same, separate family. C1 minus rule is shown with pointwise intervals only
H2   balancing (B1 or B2 per seed, chosen on inner validation) minus W2. Brier superiority over every
     confirmatory source, and noninferiority on strong sensation log loss within m_L over sources with at least
     --min-strong strong sensation votes (A11). Both required
H2m  three group balancing (B1t or B2t per seed) minus W2. Pointwise intervals only, outside every family
H3   R0 minus A0 on F sources, noninferiority within m_B, then superiority
Sensitivities  H1a over sources with at least --min-votes votes. H2 noninferiority over all sources and vote
     weighted by strong sensation count. The whole ensemble A0 fallback and the conditional analysis.
Secondary  per arm source averaged and vote weighted Brier, log loss, accuracy, macro F1, ECE, clip counts.

Usage: python score_sealed.py --data data --runs runs/final --dev-pool dev_pool.json --out runs/final_scored --confirm-frozen"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cleanstudy import config as C
from cleanstudy.data import load_primary, source_table
from cleanstudy.devpool import describe, load_dev_pool
from cleanstudy.metrics import EPS, LOGLOSS_CAP, score_block
from cleanstudy.stats import bootstrap_ci, family_h1, h2, h3, sign_flip_test, weighted_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev-pool", default="dev_pool.json", help="development pool file. Pass 'none' for the fully nested design")
    ap.add_argument("--delta", type=float, default=0.010)
    ap.add_argument("--m-B", type=float, default=0.005)
    ap.add_argument("--m-L", type=float, default=0.010)
    ap.add_argument("--min-strong", type=int, default=30)
    ap.add_argument("--min-votes", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--confirm-frozen", action="store_true")
    a = ap.parse_args()
    if not a.confirm_frozen:
        raise SystemExit("Refusing to open outer tests. Freeze code, settings and margins first, then pass --confirm-frozen.")
    os.makedirs(a.out, exist_ok=True)
    d, _ = load_primary(a.data)
    st = source_table(d)
    pool = None if a.dev_pool.lower() == "none" else load_dev_pool(a.dev_pool, st, required=True)
    dev_gids = set(pool["group_ids"]) if pool else set()
    if pool:
        print(describe(pool, st))
    rules = C.PROTOCOL["course_rules"]
    rows, fails, skipped = [], [], []
    folders = sorted(glob.glob(os.path.join(a.runs, "G*")))
    if not folders:
        raise SystemExit(f"No outer split folders (G01 to G45) found in {a.runs}")
    for folder in folders:
        seal = json.load(open(os.path.join(folder, "outer_test_sealed.json")))
        g = seal["outer_test"]
        if g in dev_gids:
            skipped.append(g)
            continue
        sub = d[d.group_id == g]
        y, strong = sub.y.values, sub.strong.values
        z = np.load(os.path.join(folder, "outer_test_sealed.npz"))
        for key in z.files:
            fam, arm, rule, run = key.split("|")
            rows.append({"group_id": g, "mgroup": sub.mgroup.iloc[0], "family": fam, "arm": arm, "rule": rule,
                         "run": int(run), **score_block(z[key], y, strong)})
        bal = os.path.join(folder, "balancing_choice.csv")
        if os.path.exists(bal):
            bdf = pd.read_csv(bal)
            if "comparator" not in bdf.columns:
                bdf["comparator"] = "four_group"
            for _, b in bdf.iterrows():
                rows.append({"group_id": g, "family": "choice", "arm": f"BAL_{b.comparator}", "rule": b.balancing_choice,
                             "run": int(b.run)})
        fb = pd.read_csv(os.path.join(folder, "fallback_log.csv"))
        for r in rules:
            fails.append({"group_id": g, "rule": r, "failed": bool((fb.rule == r).any())})
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(a.out, "per_source_runs.csv"), index=False)
    fails = pd.DataFrame(fails)
    ens = sc[sc.family != "choice"]
    n_votes = d.groupby("group_id").size()
    n_strong = d.groupby("group_id").strong.sum()

    def arm(fam, name, rule="-", metric="brier"):
        s = ens[(ens.family == fam) & (ens.arm == name) & (ens.rule == rule)]
        return s.groupby("group_id")[metric].mean()

    def bal(metric, comparator="four_group"):
        ch = sc[sc.arm == f"BAL_{comparator}"]
        vals = []
        for (g, run), c in ch.groupby(["group_id", "run"]):
            m = ens[(ens.family == "mlp") & (ens.arm == c.rule.iloc[0]) & (ens.group_id == g) & (ens.run == run)][metric]
            vals.append({"group_id": g, "v": m.iloc[0]})
        return pd.DataFrame(vals, columns=["group_id", "v"]).groupby("group_id").v.mean()

    # secondary table and clip report
    sec = []
    for (fam, an, rl), g in ens.groupby(["family", "arm", "rule"]):
        per = g.groupby("group_id")[["brier", "logloss", "accuracy", "macro_f1", "ece", "n_votes"]].mean()
        sec.append({"family": fam, "arm": an, "rule": rl, "sources": len(per),
                    "brier_source_avg": per.brier.mean(), "brier_vote_weighted": np.average(per.brier, weights=per.n_votes),
                    "logloss": per.logloss.mean(), "accuracy": per.accuracy.mean(), "macro_f1": per.macro_f1.mean(),
                    "ece": per.ece.mean(), "clipped_share": g.clipped.sum() / g.n_votes.sum(),
                    "clipped_strong_share": g.clipped_strong.sum() / max(1, g.n_strong.sum())})
    pd.DataFrame(sec).to_csv(os.path.join(a.out, "secondary_by_arm.csv"), index=False)

    out = {"margins": {"delta": a.delta, "m_B": a.m_B, "m_L": a.m_L}, "min_strong": a.min_strong, "min_votes": a.min_votes,
           "confirmatory_sources": int(ens.group_id.nunique()), "development_sources_skipped": sorted(skipped),
           "dev_pool": {k: pool[k] for k in ("group_ids", "sha256", "note")} if pool else "none, fully nested",
           "failure_rate": {}, "logloss_clip": {"eps": EPS, "cap_nats": LOGLOSS_CAP,
                                                "note": "shares per arm in secondary_by_arm.csv"}}
    for r in rules:
        out["failure_rate"][r] = float(fails[fails.rule == r].failed.mean()) if len(fails) else float("nan")
    big = set(n_votes[n_votes >= a.min_votes].index)
    enough_strong = set(n_strong[n_strong >= a.min_strong].index)
    for fam in ["mlp", "logreg", "lgbm"]:
        a0 = arm(fam, "A0")
        if a0.empty:
            continue
        h1a, h1b, c1, sens, cond, small = {}, {}, {}, {}, {}, {}
        has_ctrl = not arm(fam, "C2", rules[0]).empty  # LightGBM has no controls on A8 rungs 3 and 4
        for r in rules:
            rb = arm(fam, "RULE", r)
            h1a[r] = (a0 - rb).dropna()
            small[r] = h1a[r][h1a[r].index.isin(big)]
            if has_ctrl:
                h1b[r] = (arm(fam, "C2", r) - rb).dropna()
                dc1 = (arm(fam, "C1", r) - rb).dropna()
                c1[r] = {"mean": float(dc1.mean()), "ci_pointwise": bootstrap_ci(dc1.values)}
            failed = set(fails[(fails.rule == r) & fails.failed].group_id)
            sens[r] = h1a[r].where(~h1a[r].index.isin(failed), 0.0)
            cond[r] = h1a[r][~h1a[r].index.isin(failed)]
        fh = lambda dd: family_h1({r: v.values for r, v in dd.items()}, n_perm=a.n_perm, delta=a.delta)
        res = {"H1a": fh(h1a),
               "H1b": fh(h1b) if has_ctrl else "not run, no controls for this model family (A8 rung 3 or 4)",
               "C1_minus_rule": c1,
               f"H1a_sources_with_at_least_{a.min_votes}_votes": fh(small),
               "H1a_whole_ensemble_fallback": fh(sens),
               "H1a_conditional_label": "successful outer folds only, conditional",
               "H1a_conditional": fh(cond)}
        if fam == "mlp":
            w2b, w2l = arm(fam, "W2"), arm(fam, "W2", metric="strong_logloss")
            db = (bal("brier") - w2b).dropna()
            dl_all = (bal("strong_logloss") - w2l).dropna()
            dl = dl_all[dl_all.index.isin(enough_strong)]
            res["H2"] = h2(db.values, dl.values, a.m_L, n_perm=a.n_perm)
            res["H2"].update({"brier_sources": int(len(db)), "strong_ll_sources": int(len(dl)),
                              "strong_ll_rule": f"sources with at least {a.min_strong} strong sensation votes"})
            p_all, m_all = sign_flip_test(dl_all.values, shift=a.m_L, alternative="greater", n_perm=a.n_perm, seed=11)
            p_w, m_w = weighted_test(dl_all.values, n_strong.reindex(dl_all.index).values, shift=a.m_L,
                                     alternative="greater", n_perm=a.n_perm, seed=12)
            res["H2_noninferiority_sensitivity"] = {
                "all_sources": {"sources": int(len(dl_all)), "mean": m_all, "ni_p": p_all},
                "vote_weighted": {"sources": int(len(dl_all)), "weighted_mean": m_w, "ni_p": p_w}}
            m_b = (bal("brier", "three_group") - w2b).dropna()
            m_l = (bal("strong_logloss", "three_group") - w2l).dropna()
            m_l = m_l[m_l.index.isin(enough_strong)]
            if len(m_b):
                res["H2m_mechanism"] = {"label": "three group balancing minus W2, pointwise intervals, no test",
                                        "brier_mean": float(m_b.mean()), "brier_ci_pointwise": bootstrap_ci(m_b.values),
                                        "strong_logloss_mean": float(m_l.mean()),
                                        "strong_logloss_ci_pointwise": bootstrap_ci(m_l.values)}
            fsrc = set(st[st.mgroup == "F"].group_id) - dev_gids
            dh3 = (arm(fam, "RULE", "R0") - a0)
            dh3 = dh3[dh3.index.isin(fsrc)].dropna()
            res["H3"] = h3(dh3.values, a.m_B, n_perm=a.n_perm)
            res["H3"]["sources"] = int(len(dh3))
        out[fam] = res
    json.dump(out, open(os.path.join(a.out, "hypotheses.json"), "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
