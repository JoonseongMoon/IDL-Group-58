"""Checks the fallback path, the role checks and the weighting networks on real data with a tiny configuration.
A rule is forced to remove every 'warmer' vote in inner fold 2. The run must log the failure, train no
model for that component and reuse the matching A0 component for the rule and its controls, and the integrity
check the confirmatory scorer runs (cleanstudy.integrity) must accept those records.
W2f must start from W2a's shared parameters and give each vote a weight that ignores the rest of the mini batch,
while W2a's weights depend on it (doc 16 A12).
Usage: python selftest_pipeline.py --data data --out runs/selftest"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import cleanstudy.run_split as rs
from cleanstudy import config as C
from cleanstudy.batched_mlp import N_TOKEN, attn_weight_net, feat_weight_net, init_meta_attn, init_meta_feat
from cleanstudy.data import load_primary, median_source
from cleanstudy.integrity import check_balancing, check_fallback
from cleanstudy.rules import apply_rule as real_apply


def check_weighters():
    cpu = torch.device("cpu")
    at, ft = init_meta_attn([5, 6], 32, cpu), init_meta_feat([5, 6], 32, cpu)
    assert set(ft) == {"Wf", "bf", "Wo", "bo"} and all(torch.equal(at[k], ft[k]) for k in ft), "W2f must share W2a's init"
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 32, N_TOKEN, generator=g)
    x2 = x.clone()
    x2[:, 1:] = torch.randn(2, 31, N_TOKEN, generator=g)
    assert torch.allclose(feat_weight_net(ft, x)[:, 0], feat_weight_net(ft, x2)[:, 0]), "W2f weight depends on other votes"
    assert not torch.allclose(attn_weight_net(at, x, 2)[:, 0], attn_weight_net(at, x2, 2)[:, 0]), "W2a ignores the batch"
    print("weighting networks: W2f shares W2a's initial projection and output, weighs each vote alone, W2a does not")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    check_weighters()
    d, info = load_primary(a.data)
    calls = {"n": 0}

    def forced(name, dp, seed=0):
        keep, pool, inf = real_apply(name, dp, seed)
        if name == "R5":
            calls["n"] += 1
            if calls["n"] == 2:  # second inner fold
                keep = keep & (dp.y.values != 2)
        return keep, pool, inf
    rs.apply_rule = forced
    cfg = C.get_config("smoke", {"course_rules": ["R0", "R5"], "retention_only_rules": [], "control_reps": 2,
                                 "mlp_arms": ["A0", "RULES", "C1", "C2"], "tabular_models": ["prior", "logreg"],
                                 "tabular_arms": ["A0", "RULES", "C1", "C2"], "device": a.device,
                                 "mlp": {"max_epochs": 2, "patience": 1, "dropout": [0.1]}})
    rs.run_outer_split(d, info, median_source(d), cfg, a.out)
    fb = pd.read_csv(os.path.join(a.out, "fallback_log.csv"))
    iv = pd.read_csv(os.path.join(a.out, "inner_validation.csv"))
    assert len(fb) == 3 and set(fb.arm) == {"RULE", "C1", "C2"} and (fb.inner_fold == 2).all(), fb
    rep = iv[(iv.rule == "R5") & (iv.inner_fold == 2)]
    assert len(rep) and (rep.replaced_by.fillna("") != "").all(), "R5 fold 2 components were not replaced"
    a0 = iv[(iv.arm == "A0") & (iv.inner_fold == 2) & (iv.family == "mlp") & (iv.run == 0)].best_val_brier.values
    r5 = iv[(iv.arm == "RULE") & (iv.rule == "R5") & (iv.inner_fold == 2) & (iv.family == "mlp")].best_val_brier.values
    assert np.allclose(np.sort(a0), np.sort(r5)), "replacement is not the A0 component"
    other = iv[(iv.rule == "R5") & (iv.inner_fold != 2)]
    assert (other.replaced_by.fillna("") == "").all(), "components outside the failed fold were replaced"
    assert open(os.path.join(a.out, "separation_checks.txt")).read().startswith("PASS")
    sup = pd.read_csv(os.path.join(a.out, "class_support.csv"))
    f2 = sup[(sup.arm == "RULE") & (sup.rule == "R5") & (sup.inner_fold == 2)]
    assert len(f2) == 1 and f2.n_warmer.iloc[0] == 0 and bool(f2.failed.iloc[0]), f2
    problems = check_fallback(a.out) + check_balancing(a.out, cfg)
    assert not problems, problems
    print("pipeline self test passed. Fallback logged for RULE, C1 and C2 in fold 2 and filled from A0, "
          "class support shows the emptied class, the integrity check accepts the records")


if __name__ == "__main__":
    main()
