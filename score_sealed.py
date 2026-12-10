"""Open the sealed outer test predictions once and run the confirmatory analysis (doc 16 sections 1, 8, 14).
Only for the frozen full run over the confirmatory sources. It refuses to run without --confirm-frozen.

Everything that decides the analysis comes from freeze.json (freeze.py, A12): the confirmatory sources, the course
rules, the expected ensembles, delta, m_B, m_L, the minimum counts and the number of permutations. Before any
prediction is opened, cleanstudy.integrity checks the whole run folder against it (every confirmatory split
present and finished, frozen configuration, code and data, sealed hashes, the expected ensembles, the fallback
records). Any problem stops the scorer with integrity_report.json and nothing scored. A run still in progress can
be checked with --check-only, which opens no prediction and needs no --confirm-frozen. Both stop if the code, the scorer included, differs from the frozen code. There is no option to score
an incomplete run, since that would open confirmatory outer tests before the run is complete.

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
           The weighting comparisons BAL - W2a, W2 - W2f, W2f - W2a and W2 - W2a, pointwise intervals only (A12).

Usage
  python score_sealed.py --data data --freeze freeze.json --runs runs/final --out runs/final_scored --check-only
  python score_sealed.py --data data --freeze freeze.json --runs runs/final --out runs/final_scored --confirm-frozen"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from cleanstudy.data import load_primary, source_table
from cleanstudy.integrity import check_run
from cleanstudy.provenance import frozen_code_diff
from cleanstudy.metrics import EPS, LOGLOSS_CAP, score_block
from cleanstudy.stats import bootstrap_ci, family_h1, h2, h3, sign_flip_test, weighted_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", required=True, help="freeze.json written by freeze.py")
    ap.add_argument("--check-only", action="store_true", help="check the run folder, open nothing")
    ap.add_argument("--confirm-frozen", action="store_true")
    a = ap.parse_args()
    if not (a.confirm_frozen or a.check_only):
        raise SystemExit("Refusing to open outer tests. Freeze code, settings and margins first, then pass --confirm-frozen.")
    fz_raw = open(a.freeze, "rb").read()
    fz = json.loads(fz_raw)
    if not fz.get("frozen"):
        raise SystemExit(f"{a.freeze} is not a freeze file written by freeze.py")
    changed = frozen_code_diff(fz)
    if changed:  # the scorer and the integrity check are frozen code too
        raise SystemExit(f"The code differs from the frozen code in {changed}. Check out the frozen commit "
                         f"{fz['code']['git_commit']} before checking or scoring.")
    an = fz["analysis"]
    a.delta, a.m_B, a.m_L = an["delta"], an["m_B"], an["m_L"]
    a.min_strong, a.min_votes, a.n_perm = an["min_strong"], an["min_votes"], an["n_perm"]
    os.makedirs(a.out, exist_ok=True)
    d, info = load_primary(a.data)
    if info["sha256"] != fz["data"]["sha256"]:
        raise SystemExit("Data files differ from the frozen data")
    st = source_table(d)
    n_votes_all = d.groupby("group_id").size().to_dict()
    problems, folders = check_run(a.runs, fz, n_votes_all)
    report = {"freeze_sha256": hashlib.sha256(fz_raw).hexdigest(), "runs": os.path.abspath(a.runs),
              "confirmatory_sources": len(fz["confirmatory_sources"]), "folders_checked": len(folders),
              "passed": not problems, "problems": problems}
    json.dump(report, open(os.path.join(a.out, "integrity_report.json"), "w"), indent=2)
    if problems:
        raise SystemExit(f"Integrity check failed, nothing scored ({len(problems)} problems, "
                         f"see {os.path.join(a.out, 'integrity_report.json')}):\n  " + "\n  ".join(problems[:20]))
    print(f"Integrity check passed for {len(folders)} confirmatory splits")
    if a.check_only:
        return
    dev_gids = set(fz["dev_pool"]["group_ids"])
    rules = fz["config"]["course_rules"]
    rows, fails, skipped = [], [], sorted(dev_gids)
    for folder in folders:
        seal = json.load(open(os.path.join(folder, "outer_test_sealed.json")))
        g = seal["outer_test"]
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
           "n_perm": a.n_perm, "freeze_sha256": report["freeze_sha256"], "integrity": "passed",
           "confirmatory_sources": int(ens.group_id.nunique()), "development_sources_skipped": sorted(skipped),
           "dev_pool": fz["dev_pool"],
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
            sec = {"label": "secondary weighting comparisons, pointwise intervals, no test (A12). Positive favours the "
                            "second arm. W2 - W2f is the value of the 14 vote features, W2f - W2a the value of attention "
                            "across the mini batch together with its extra parameters"}
            for name, x, y in (("BAL - W2a", None, "W2a"), ("W2 - W2f", "W2", "W2f"),
                               ("W2f - W2a", "W2f", "W2a"), ("W2 - W2a", "W2", "W2a")):
                if arm(fam, y).empty:
                    continue
                entry = {}
                for metric in ("brier", "strong_logloss"):
                    xs = bal(metric) if x is None else arm(fam, x, metric=metric)
                    dd = (xs - arm(fam, y, metric=metric)).dropna()
                    if metric == "strong_logloss":
                        dd = dd[dd.index.isin(enough_strong)]
                    if len(dd) > 1:
                        entry[metric] = {"sources": int(len(dd)), "mean": float(dd.mean()),
                                         "ci_pointwise": bootstrap_ci(dd.values)}
                sec[name] = entry
            res["weighting_secondary"] = sec
        out[fam] = res
    json.dump(out, open(os.path.join(a.out, "hypotheses.json"), "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
