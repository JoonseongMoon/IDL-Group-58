"""Checks score_sealed.py and score_dev_pool.py end to end on SYNTHETIC predictions, so no real outer test is opened.
It writes fake split folders for every source with random probabilities in which one rule is built to help,
one to hurt and two to equal A0, then runs the scorers and checks that the decisions point the right way.
One synthetic arm puts probability 0 on the true class of a few votes, so the log loss clip report is exercised.
A synthetic development pool of eight sources (3 F, 3 P, 2 S, with G01) checks that the confirmatory scorer
skips them (37 confirmatory sources), that the development scorer refuses a folder of confirmatory sources,
and that it scores the development folders alone.
Usage: python selftest_scoring.py --data data --tmp runs/selftest_scoring"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from cleanstudy.data import load_primary, source_table

TEST_POOL = ["G01", "G04", "G07", "G02", "G03", "G05", "G06", "G13"]  # synthetic, not the real development pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tmp", required=True)
    a = ap.parse_args()
    d, _ = load_primary(a.data)
    st = source_table(d)
    rng = np.random.default_rng(0)
    for _, s in st.iterrows():
        out = os.path.join(a.tmp, "splits", s.group_id)
        os.makedirs(out, exist_ok=True)
        y = d.y.values[d.src.values == s.src]
        base = np.full((len(y), 3), 1 / 3)
        truth = np.eye(3)[y]
        z = {}
        # sharpness toward the truth controls skill. R5 helps, N2 hurts, others equal A0
        for arm, rule, runs, gain in [("A0", "-", 3, 0.20), ("RULE", "R0", 3, 0.20), ("RULE", "R6", 3, 0.20),
                                      ("RULE", "R5", 3, 0.26), ("RULE", "N2", 3, 0.05),
                                      ("C1", "R0", 10, 0.20), ("C1", "R6", 10, 0.20), ("C1", "R5", 10, 0.20), ("C1", "N2", 10, 0.20),
                                      ("C2", "R0", 10, 0.20), ("C2", "R6", 10, 0.20), ("C2", "R5", 10, 0.20), ("C2", "N2", 10, 0.20),
                                      ("B1", "-", 3, 0.20), ("B2", "-", 3, 0.21), ("B1t", "-", 3, 0.17), ("B2t", "-", 3, 0.18),
                                      ("W2", "-", 3, 0.24), ("W2a", "-", 1, 0.235)]:
            for j in range(runs):
                # Noise SD 0.003. With 0.01 the per source Brier difference between two equal arms has SD near
                # 0.009, so H3 on 16 F sources passed its 0.005 margin only by luck (DEV_LOG, 21 October)
                g = np.clip(gain + rng.normal(0, 0.003), 0, 0.6)
                p = (1 - g) * base + g * truth
                if arm == "RULE" and rule == "N2":
                    # starved class: zero probability on the true class of the first two warmer votes
                    w = np.where(y == 2)[0][:2]
                    p[w] = np.eye(3)[(y[w] + 1) % 3]
                z[f"mlp|{arm}|{rule}|{j}"] = p.astype(np.float32)
                if arm in ("A0", "RULE") and j == 0:  # LightGBM without controls, as on A8 rungs 3 and 4
                    z[f"lgbm|{arm}|{rule}|0"] = p.astype(np.float32)
        np.savez_compressed(os.path.join(out, "outer_test_sealed.npz"), **z)
        json.dump({"outer_test": s.group_id}, open(os.path.join(out, "outer_test_sealed.json"), "w"))
        pd.DataFrame({"comparator": ["four_group"] * 3 + ["three_group"] * 3, "run": [0, 1, 2] * 2,
                      "balancing_choice": ["B2"] * 3 + ["B2t"] * 3, "mean_val_brier": [0.5] * 6}).to_csv(
            os.path.join(out, "balancing_choice.csv"), index=False)
        pd.DataFrame(columns=["outer_test", "inner_fold", "rule", "arm", "failed_classes", "replaced_by"]).to_csv(
            os.path.join(out, "fallback_log.csv"), index=False)
        pd.DataFrame({"family": ["mlp", "mlp"], "arm": ["W2", "W2a"], "rule": ["-", "-"], "run": [0, 0],
                      "setting": [3, 1], "mean_val_brier": [0.5, 0.5]}).to_csv(os.path.join(out, "selection.csv"), index=False)
        g_rows, c_rows = [], []
        for armname, setting in (("W2", 3), ("W2a", 1), ("W2", 0)):  # setting 0 of W2 was not selected
            for c in range(3):
                for strong in (False, True):
                    g_rows.append({"class": c, "strong_sensation": strong, "n": 100, "mean_weight": 1 + 0.1 * c + 0.2 * strong,
                                   "mean_loss": 1.0, "outer_test": s.group_id, "arm": armname, "run": 0, "inner_fold": 1,
                                   "setting": setting})
            for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, np.inf)]:
                c_rows.append({"kind": "training_rows", "loss_lo": lo, "loss_hi": hi, "n": 50,
                               "mean_weight": 1.2 - 0.1 * lo if armname == "W2" else 0.8 + 0.1 * lo,
                               "outer_test": s.group_id, "arm": armname, "run": 0, "inner_fold": 1, "setting": setting})
        pd.DataFrame(g_rows).to_csv(os.path.join(out, "w2_weights_by_group.csv"), index=False)
        pd.DataFrame(c_rows).to_csv(os.path.join(out, "w2_weight_curve.csv"), index=False)
    pool_file = os.path.join(a.tmp, "dev_pool_test.json")
    json.dump({"sources": TEST_POOL, "merged_into_dev": [], "note": "synthetic test pool"}, open(pool_file, "w"))
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "score_sealed.py"), "--data", a.data, "--runs",
                    os.path.join(a.tmp, "splits"), "--out", os.path.join(a.tmp, "scored"), "--confirm-frozen",
                    "--dev-pool", pool_file, "--n-perm", "20000"], check=True, stdout=subprocess.DEVNULL)
    res = json.load(open(os.path.join(a.tmp, "scored", "hypotheses.json")))
    assert res["confirmatory_sources"] == len(st) - 8 and res["development_sources_skipped"] == sorted(TEST_POOL), res
    print(f"confirmatory sources {res['confirmatory_sources']}, development sources skipped {res['development_sources_skipped']}")
    h = res["mlp"]
    dec = {r["rule"]: r["decision"] for r in h["H1a"]}
    print("H1a decisions on synthetic data", dec)
    assert dec["R5"].startswith("benefit") and dec["N2"].startswith("harm"), dec
    assert dec["R0"] == dec["R6"] == "no meaningful difference", dec
    strong = d.groupby("group_id").strong.sum()
    conf = [g for g in st.group_id if g not in TEST_POOL]
    n_ok = int((strong.reindex(conf) >= 30).sum())
    assert h["H2"]["strong_ll_sources"] == n_ok and h["H2_noninferiority_sensitivity"]["all_sources"]["sources"] == len(conf)
    print(f"H2 noninferiority over {n_ok} of {len(conf)} confirmatory sources with at least 30 strong sensation votes")
    f_conf = int(((st.mgroup == "F") & ~st.group_id.isin(TEST_POOL)).sum())
    assert h["H3"]["sources"] == f_conf, (h["H3"], f_conf)
    print("H2", h["H2"])
    print("H2m", h["H2m_mechanism"])
    print("H3", h["H3"])
    assert h["H2"]["supported"] and h["H3"]["noninferior"]
    assert h["H2m_mechanism"]["brier_mean"] > h["H2"]["brier_mean"], "three group comparator should be weaker here"
    clip = pd.read_csv(os.path.join(a.tmp, "scored", "secondary_by_arm.csv"))
    n2 = clip[(clip.arm == "RULE") & (clip.rule == "N2")].clipped_share.min()
    others = clip[~((clip.arm == "RULE") & (clip.rule == "N2"))].clipped_share.sum()
    print(f"clipped share, N2 {n2:.5f}, all other arms {others}, cap {res['logloss_clip']['cap_nats']:.2f} nats")
    assert n2 > 0 and others == 0
    assert set(clip.columns) >= {"accuracy", "macro_f1", "ece", "brier_vote_weighted"}
    assert isinstance(res["lgbm"]["H1b"], str) and len(res["lgbm"]["H1a"]) == 4, "family without controls"
    print("LightGBM without controls: H1a run, H1b", res["lgbm"]["H1b"])

    # development scorer. It must refuse the full folder, then score the development folders alone
    dev_cmd = [sys.executable, os.path.join(here, "score_dev_pool.py"), "--data", a.data, "--dev-pool", pool_file]
    r = subprocess.run(dev_cmd + ["--runs", os.path.join(a.tmp, "splits"), "--out", os.path.join(a.tmp, "dev_refused")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "Refusing to score" in (r.stderr + r.stdout), r.stderr[-500:]
    print("development scorer refused a folder with confirmatory outer tests")
    dev_runs = os.path.join(a.tmp, "dev_runs")
    shutil.rmtree(dev_runs, ignore_errors=True)
    for g in TEST_POOL:
        shutil.copytree(os.path.join(a.tmp, "splits", g), os.path.join(dev_runs, g))
    os.makedirs(os.path.join(dev_runs, "G99"))  # an unfinished folder is left out, not an error
    subprocess.run(dev_cmd + ["--runs", dev_runs, "--out", os.path.join(a.tmp, "dev_scored")], check=True,
                   stdout=subprocess.DEVNULL)
    out = os.path.join(a.tmp, "dev_scored")
    summ = pd.read_csv(os.path.join(out, "dev_summary.csv"))
    con = pd.read_csv(os.path.join(out, "dev_contrasts.csv"))
    assert (summ.sources == 8).all() and {"mlp BAL", "mlp BALt", "mlp W2a", "mlp R5"} <= set(summ.arm), summ.arm.tolist()
    r5 = summ.set_index("arm").loc["mlp R5"]
    assert r5.a0_minus_arm > 0 and r5.sources_better_than_a0 >= 7, r5
    h3row = con[con.contrast.str.startswith("H3")].iloc[0]
    assert h3row.dev_sources == 3 and h3row.confirmatory_sources == f_conf, h3row
    wg = pd.read_csv(os.path.join(out, "dev_w2_weights_by_group.csv"))
    assert set(zip(wg.arm, wg.setting)) == {("W2", 3), ("W2a", 1)}, "weight figure must use selected settings only"
    for f in ["dev_per_source.csv", "dev_report.md", "dev_paired_differences.png", "w2_weights.png"]:
        assert os.path.exists(os.path.join(out, f)), f
    print(f"development scorer wrote {len(summ)} arms and {len(con)} contrasts for 8 synthetic development sources")
    print("scoring self test passed on synthetic predictions")


if __name__ == "__main__":
    main()
