"""Checks score_sealed.py and score_dev_pool.py end to end on SYNTHETIC predictions, so no real outer test is opened.

A synthetic freeze file is written with freeze.py (protocol arms, LightGBM without controls as on A8 rungs 3 and
4, a synthetic development pool of eight sources with G01, 20,000 permutations). Fake split folders then hold
random probabilities for exactly the frozen ensembles, with one rule built to help, one to hurt and two to equal
A0. One synthetic arm puts probability 0 on the true class of a few votes, so the log loss clip report is
exercised, and one split carries a correctly logged fallback.

Checks
  the confirmatory scorer passes the integrity check, scores the 37 confirmatory sources and decides the right way
  the integrity check refuses a missing split, a changed prediction file, another configuration, a missing
  ensemble, a fallback that was not replaced and a development source in the confirmatory folder, and opens nothing
  the development scorer refuses a folder of confirmatory sources and scores the development folders alone
Usage: python selftest_scoring.py --data data --tmp runs/selftest_scoring"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from cleanstudy.data import load_primary, source_table

TEST_POOL = ["G01", "G04", "G07", "G02", "G03", "G05", "G06", "G13"]  # synthetic, not the real development pool
HERE = os.path.dirname(os.path.abspath(__file__))
GAIN = {("RULE", "R5"): 0.26, ("RULE", "N2"): 0.05, ("B2", "-"): 0.21, ("B1t", "-"): 0.17, ("B2t", "-"): 0.18,
        ("W2", "-"): 0.24, ("W2a", "-"): 0.235, ("W2f", "-"): 0.23}
FALLBACK_SPLIT, FALLBACK_RULE, FALLBACK_FOLD = "G08", "R5", 2


def write_split(out, g, y, keys, fz, rng, n_votes):
    os.makedirs(out, exist_ok=True)
    base = np.full((len(y), 3), 1 / 3)
    truth = np.eye(3)[y]
    z = {}
    for key in keys:
        fam, arm, rule, run = key.split("|")
        # sharpness toward the truth controls skill. Noise SD 0.003. With 0.01 the per source Brier difference
        # between two equal arms has SD near 0.009, so H3 passed its margin only by luck (DEV_LOG, 21 October)
        gain = GAIN.get((arm, rule), 0.20)
        p = (1 - np.clip(gain + rng.normal(0, 0.003), 0, 0.6)) * base + np.clip(gain, 0, 0.6) * truth
        p = p / p.sum(1, keepdims=True)
        if fam == "mlp" and arm == "RULE" and rule == "N2":
            w = np.where(y == 2)[0][:2]  # starved class, zero probability on the true class of two warmer votes
            p[w] = np.eye(3)[(y[w] + 1) % 3]
        z[key] = p.astype(np.float32)
    npz = os.path.join(out, "outer_test_sealed.npz")
    np.savez_compressed(npz, **z)
    json.dump({"outer_test": g, "n_test_votes": n_votes, "n_ensembles": len(z),
               "sha256": hashlib.sha256(open(npz, "rb").read()).hexdigest(), "config_sha256": fz["config_sha256"],
               "code_sha256": fz["code"]["sha256"], "data_sha256": fz["data"]["sha256"]},
              open(os.path.join(out, "outer_test_sealed.json"), "w"))
    json.dump({"synthetic": True}, open(os.path.join(out, "timing.json"), "w"))
    pd.DataFrame({"comparator": ["four_group"] * 3 + ["three_group"] * 3, "run": [0, 1, 2] * 2,
                  "balancing_choice": ["B2"] * 3 + ["B2t"] * 3, "mean_val_brier": [0.5] * 6}).to_csv(
        os.path.join(out, "balancing_choice.csv"), index=False)
    rules = fz["config"]["course_rules"]
    iv = [{"family": "mlp", "arm": "RULE", "rule": r, "run": 0, "inner_fold": k, "setting": 0, "replaced_by": ""}
          for r in rules for k in range(1, 6)]
    iv += [{"family": "mlp", "arm": c, "rule": r, "run": 0, "inner_fold": k, "setting": 0, "replaced_by": ""}
           for c in ("C1", "C2") for r in rules for k in range(1, 6)]
    sup = [{"inner_fold": k, "arm": "RULE", "rule": r, "failed": False} for r in rules for k in range(1, 6)]
    fb = pd.DataFrame(columns=["outer_test", "inner_fold", "rule", "arm", "failed_classes", "replaced_by"])
    if g == FALLBACK_SPLIT:
        fb = pd.DataFrame([{"outer_test": g, "inner_fold": FALLBACK_FOLD, "rule": FALLBACK_RULE, "arm": a,
                            "failed_classes": "warmer", "replaced_by": "A0 component"} for a in ("RULE", "C1", "C2")])
        for row in iv:
            if row["rule"] == FALLBACK_RULE and row["inner_fold"] == FALLBACK_FOLD:
                row["replaced_by"] = "('A0', '-', 0, 1, 0)"
        for row in sup:
            if row["rule"] == FALLBACK_RULE and row["inner_fold"] == FALLBACK_FOLD:
                row["failed"] = True
    fb.to_csv(os.path.join(out, "fallback_log.csv"), index=False)
    pd.DataFrame(iv).to_csv(os.path.join(out, "inner_validation.csv"), index=False)
    pd.DataFrame(sup).to_csv(os.path.join(out, "class_support.csv"), index=False)
    pd.DataFrame({"family": ["mlp"] * 3, "arm": ["W2", "W2a", "W2f"], "rule": ["-"] * 3, "run": [0] * 3,
                  "setting": [3, 1, 2], "mean_val_brier": [0.5] * 3}).to_csv(os.path.join(out, "selection.csv"), index=False)
    g_rows, c_rows = [], []
    for armname, setting in (("W2", 3), ("W2a", 1), ("W2f", 2), ("W2", 0)):  # setting 0 of W2 was not selected
        for c in range(3):
            for strong in (False, True):
                g_rows.append({"class": c, "strong_sensation": strong, "n": 100, "mean_weight": 1 + 0.1 * c + 0.2 * strong,
                               "mean_loss": 1.0, "outer_test": g, "arm": armname, "run": 0, "inner_fold": 1,
                               "setting": setting})
        for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, np.inf)]:
            c_rows.append({"kind": "training_rows", "loss_lo": lo, "loss_hi": hi, "n": 50,
                           "mean_weight": 1.2 - 0.1 * lo if armname == "W2" else 0.8 + 0.1 * lo,
                           "outer_test": g, "arm": armname, "run": 0, "inner_fold": 1, "setting": setting})
    pd.DataFrame(g_rows).to_csv(os.path.join(out, "w2_weights_by_group.csv"), index=False)
    pd.DataFrame(c_rows).to_csv(os.path.join(out, "w2_weight_curve.csv"), index=False)


def linked_copy(src, dst):
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, copy_function=os.link)


def replace_file(path, write):
    os.remove(path)  # hard linked copies share the file, so write a new one rather than truncating it
    write(path)


def expect_refusal(cmd, runs, what, needle):
    r = subprocess.run(cmd + ["--runs", runs, "--check-only"], capture_output=True, text=True)
    msg = r.stderr + r.stdout
    assert r.returncode != 0 and "Integrity check failed" in msg and needle in msg, (what, msg[-800:])
    print(f"  refused: {what}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tmp", required=True)
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    d, _ = load_primary(a.data)
    st = source_table(d)
    pool_file = os.path.join(a.tmp, "dev_pool_test.json")
    json.dump({"sources": TEST_POOL, "merged_into_dev": [], "note": "synthetic test pool"}, open(pool_file, "w"))
    freeze = os.path.join(a.tmp, "freeze_test.json")
    subprocess.run([sys.executable, os.path.join(HERE, "freeze.py"), "--data", a.data, "--out", freeze,
                    "--dev-pool", pool_file, "--n-perm", "20000", "--allow-dirty", "--no-lgbm-controls",
                    "--set", json.dumps({"tabular_models": ["lgbm"], "tabular_arms": ["A0", "RULES", "C1", "C2"]})],
                   check=True, stdout=subprocess.DEVNULL)
    fz = json.load(open(freeze))
    keys = fz["expected_ensembles"]
    assert {"mlp|W2a|-|2", "mlp|W2f|-|2", "lgbm|RULE|N2|0"} <= set(keys) and not any(k.startswith("lgbm|C1") for k in keys)
    print(f"synthetic freeze: {len(keys)} ensembles per split, {len(fz['confirmatory_sources'])} confirmatory sources")

    rng = np.random.default_rng(0)
    splits, dev_runs = os.path.join(a.tmp, "splits"), os.path.join(a.tmp, "dev_runs")
    for p in (splits, dev_runs):
        shutil.rmtree(p, ignore_errors=True)
    for _, s in st.iterrows():
        y = d.y.values[d.src.values == s.src]
        root = dev_runs if s.group_id in TEST_POOL else splits
        write_split(os.path.join(root, s.group_id), s.group_id, y, keys, fz, rng, int(len(y)))

    cmd = [sys.executable, os.path.join(HERE, "score_sealed.py"), "--data", a.data, "--freeze", freeze,
           "--out", os.path.join(a.tmp, "scored")]
    subprocess.run(cmd + ["--runs", splits, "--confirm-frozen"], check=True, stdout=subprocess.DEVNULL)
    res = json.load(open(os.path.join(a.tmp, "scored", "hypotheses.json")))
    assert res["integrity"] == "passed" and res["n_perm"] == 20000
    assert res["confirmatory_sources"] == len(st) - 8 and res["development_sources_skipped"] == sorted(TEST_POOL), res
    print(f"confirmatory sources {res['confirmatory_sources']}, development sources left out {res['development_sources_skipped']}")
    h = res["mlp"]
    dec = {r["rule"]: r["decision"] for r in h["H1a"]}
    print("H1a decisions on synthetic data", dec)
    assert dec["R5"].startswith("benefit") and dec["N2"].startswith("harm"), dec
    assert dec["R0"] == dec["R6"] == "no meaningful difference", dec
    strong = d.groupby("group_id").strong.sum()
    conf = [g for g in st.group_id if g not in TEST_POOL]
    n_ok = int((strong.reindex(conf) >= 30).sum())
    assert h["H2"]["strong_ll_sources"] == n_ok and h["H2_noninferiority_sensitivity"]["all_sources"]["sources"] == len(conf)
    f_conf = int(((st.mgroup == "F") & ~st.group_id.isin(TEST_POOL)).sum())
    assert h["H3"]["sources"] == f_conf, (h["H3"], f_conf)
    assert h["H2"]["supported"] and h["H3"]["noninferior"]
    assert h["H2m_mechanism"]["brier_mean"] > h["H2"]["brier_mean"], "three group comparator should be weaker here"
    ws = h["weighting_secondary"]
    assert set(ws) >= {"BAL - W2a", "W2 - W2f", "W2f - W2a", "W2 - W2a"}, ws.keys()
    # synthetic skill W2 0.24 > W2a 0.235 > W2f 0.23, so W2 - W2f favours W2 (negative) and W2f - W2a favours W2a
    assert ws["W2f - W2a"]["brier"]["mean"] > 0 and ws["W2 - W2f"]["brier"]["mean"] < 0, ws
    print("weighting comparisons", {k: round(v["brier"]["mean"], 4) for k, v in ws.items() if k != "label"})
    print(f"rule failure rate with one logged fallback in {FALLBACK_SPLIT}: {res['failure_rate']}")
    assert abs(res["failure_rate"][FALLBACK_RULE] - 1 / len(conf)) < 1e-12
    clip = pd.read_csv(os.path.join(a.tmp, "scored", "secondary_by_arm.csv"))
    n2 = clip[(clip.family == "mlp") & (clip.arm == "RULE") & (clip.rule == "N2")].clipped_share.min()
    others = clip[~((clip.family == "mlp") & (clip.arm == "RULE") & (clip.rule == "N2"))].clipped_share.sum()
    assert n2 > 0 and others == 0
    assert isinstance(res["lgbm"]["H1b"], str) and len(res["lgbm"]["H1a"]) == 4, "family without controls"

    # the integrity check must stop each of these before anything is opened
    print("integrity check on tampered copies, --check-only")
    bad = os.path.join(a.tmp, "tampered")
    victim = conf[3]
    linked_copy(splits, bad)
    shutil.rmtree(os.path.join(bad, victim))
    expect_refusal(cmd, bad, "a confirmatory split is missing", victim)

    linked_copy(splits, bad)
    npz = os.path.join(bad, victim, "outer_test_sealed.npz")
    zz = dict(np.load(npz))
    zz["mlp|A0|-|0"] = zz["mlp|A0|-|0"][:, [1, 0, 2]]
    replace_file(npz, lambda p: np.savez_compressed(p, **zz))
    expect_refusal(cmd, bad, "a prediction file changed after sealing", "does not match the sha256")

    linked_copy(splits, bad)
    sj = os.path.join(bad, victim, "outer_test_sealed.json")
    seal = json.load(open(sj))
    replace_file(sj, lambda p: json.dump(dict(seal, config_sha256="0" * 64), open(p, "w")))
    expect_refusal(cmd, bad, "a split from another configuration", "configuration differs")

    linked_copy(splits, bad)
    zz = dict(np.load(npz))
    zz.pop("mlp|W2f|-|1")
    replace_file(npz, lambda p: np.savez_compressed(p, **zz))
    seal = json.load(open(sj))
    replace_file(sj, lambda p: json.dump(dict(seal, sha256=hashlib.sha256(open(npz, "rb").read()).hexdigest()), open(p, "w")))
    expect_refusal(cmd, bad, "an expected ensemble is missing", "mlp|W2f|-|1")

    linked_copy(splits, bad)
    ivp = os.path.join(bad, FALLBACK_SPLIT, "inner_validation.csv")
    iv = pd.read_csv(ivp)
    iv.loc[iv.arm == "C2", "replaced_by"] = np.nan
    replace_file(ivp, lambda p: iv.to_csv(p, index=False))
    expect_refusal(cmd, bad, "a failed component was trained instead of replaced", "trained instead of replaced")

    linked_copy(splits, bad)
    bp = os.path.join(bad, victim, "balancing_choice.csv")
    bc = pd.read_csv(bp)
    replace_file(bp, lambda p: bc[~((bc.comparator == "four_group") & (bc.run == 1))].to_csv(p, index=False))
    expect_refusal(cmd, bad, "a balancing choice is missing for one seed", "balancing_choice.csv has runs")

    fz_bad = os.path.join(a.tmp, "freeze_other_code.json")
    other = json.loads(json.dumps(fz))
    other["code"]["sha256"] = "0" * 64
    other["code"]["files"]["score_sealed.py"] = "0" * 64
    json.dump(other, open(fz_bad, "w"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "score_sealed.py"), "--data", a.data, "--freeze", fz_bad,
                        "--out", os.path.join(a.tmp, "scored_other"), "--runs", splits, "--check-only"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "score_sealed.py" in (r.stderr + r.stdout), (r.stderr + r.stdout)[-500:]
    print("  refused: the scorer code differs from the frozen code")

    linked_copy(splits, bad)
    shutil.copytree(os.path.join(dev_runs, "G01"), os.path.join(bad, "G01"), copy_function=os.link)
    expect_refusal(cmd, bad, "a development source in the confirmatory folder", "not confirmatory splits")
    shutil.rmtree(bad)
    assert not os.path.exists(os.path.join(a.tmp, "scored_tampered"))

    # development scorer. It must refuse the confirmatory folder, then score the development folders alone
    dev_cmd = [sys.executable, os.path.join(HERE, "score_dev_pool.py"), "--data", a.data, "--dev-pool", pool_file]
    r = subprocess.run(dev_cmd + ["--runs", splits, "--out", os.path.join(a.tmp, "dev_refused")], capture_output=True, text=True)
    assert r.returncode != 0 and "Refusing to score" in (r.stderr + r.stdout), r.stderr[-500:]
    print("development scorer refused a folder with confirmatory outer tests")
    os.makedirs(os.path.join(dev_runs, "G99"), exist_ok=True)  # an unfinished folder is left out, not an error
    subprocess.run(dev_cmd + ["--runs", dev_runs, "--out", os.path.join(a.tmp, "dev_scored")], check=True,
                   stdout=subprocess.DEVNULL)
    out = os.path.join(a.tmp, "dev_scored")
    summ = pd.read_csv(os.path.join(out, "dev_summary.csv"))
    con = pd.read_csv(os.path.join(out, "dev_contrasts.csv"))
    assert (summ.sources == 8).all() and {"mlp BAL", "mlp BALt", "mlp W2a", "mlp W2f", "mlp R5"} <= set(summ.arm), summ.arm.tolist()
    r5 = summ.set_index("arm").loc["mlp R5"]
    assert r5.a0_minus_arm > 0 and r5.sources_better_than_a0 >= 7, r5
    assert {"Secondary, W2 - W2f (Brier)", "Secondary, W2f - W2a (Brier)"} <= set(con.contrast), con.contrast.tolist()
    h3row = con[con.contrast.str.startswith("H3")].iloc[0]
    assert h3row.dev_sources == 3 and h3row.confirmatory_sources == f_conf, h3row
    wg = pd.read_csv(os.path.join(out, "dev_w2_weights_by_group.csv"))
    assert set(zip(wg.arm, wg.setting)) == {("W2", 3), ("W2a", 1), ("W2f", 2)}, "weight figure must use selected settings only"
    for f in ["dev_per_source.csv", "dev_report.md", "dev_paired_differences.png", "w2_weights.png"]:
        assert os.path.exists(os.path.join(out, f)), f
    print(f"development scorer wrote {len(summ)} arms and {len(con)} contrasts for 8 synthetic development sources")
    print("scoring self test passed on synthetic predictions")


if __name__ == "__main__":
    main()
