"""Synthetic smoke test for W2, W2f and W2a; no study data are opened.

Usage: python selftest_weighters.py [--out runs/selftest_weighters]
Without --out, generated run files are removed when the test finishes.
"""
import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from cleanstudy import batched_mlp as bm
from cleanstudy.config import CLASSES, get_config
from cleanstudy.data import DUP_COLS
from cleanstudy.metrics import brier_rows
from cleanstudy.run_split import run_outer_split


ARMS = {"W2", "W2f", "W2a"}


def synthetic_data(seed=42):
    """Eleven disjoint sources, each with 24 rows and all three preferences."""
    rng = np.random.default_rng(seed)
    rows = []
    for src in range(11):
        mgroup = ("F", "P", "S")[src % 3]
        for i in range(24):
            y, cls = i % 3, i % 7 - 3
            row = dict.fromkeys(DUP_COLS, 0.0)
            row.update({
                "timestamp": f"synthetic-{src}-{i}", "age": 20 + i, "gender": "female",
                "ht": 165.0, "wt": 60.0, "ta": 22.0 + (y - 1) + rng.normal(),
                "tr": 23.0, "tg": 23.0, "rh": 45.0 + rng.normal(0, 5),
                "vel": rng.uniform(0.01, 0.3), "clo": rng.uniform(0.3, 1.0),
                "met": rng.uniform(1.0, 1.8), "t_out": 18.0,
                "thermal_sensation": cls, "thermal_acceptability": "acceptable",
                "thermal_preference": CLASSES[y], "thermal_comfort": 0.0,
                "src": src, "group_id": f"G{src + 1:02d}", "publication": f"synthetic-source-{src}",
                "mgroup": mgroup, "cooling_type": ("air conditioned", "naturally ventilated", "mixed mode")[src % 3],
                "y": y, "cls": cls, "strong": abs(cls) >= 2, "has_tav": True,
            })
            if mgroup == "P" and i % 4 == 0:
                row["rh"] = np.nan
            if mgroup == "S":
                row["met"] = np.nan
            rows.append(row)
    d = pd.DataFrame(rows)
    assert len(d) == 264 and d.groupby("src").size().eq(24).all()
    assert set(DUP_COLS) <= set(d.columns)
    info = {"synthetic": True, "rows": len(d), "sources": int(d.src.nunique()), "sha256": {}}
    return d, info


def check_run(out_dir):
    torch.set_num_threads(1)
    final = get_config("final_reconstruction")
    assert ARMS.issubset(final["mlp_arms"])
    assert (final["inner_folds_run"], final["main_seeds"], final["control_reps"]) == (5, 3, 10)

    # Raw W2f predictions are independent across votes. Normalization happens later.
    meta = bm.init_meta_ff([17], torch.device("cpu"))
    features = torch.randn(1, 4, bm.N_TOKEN, generator=torch.Generator().manual_seed(58))
    original = bm.ff_weight_net(meta, features)
    features[:, 1:] += 5
    perturbed = bm.ff_weight_net(meta, features)
    assert torch.equal(original[:, 0], perturbed[:, 0])
    assert (original[:, 1:] != perturbed[:, 1:]).any()

    d, info = synthetic_data()
    cfg = get_config("smoke", {
        "device": "cpu", "open_outer": True, "inner_folds_run": 2,
        "course_rules": [], "retention_only_rules": [], "mlp_arms": ["W2", "W2f", "W2a"],
        "tabular_models": [], "tabular_arms": [], "cpu_workers": 1,
        "mlp": {"hidden": [16, 8], "lr": [3e-3], "weight_decay": [0.0], "dropout": [0.0],
                "batch_size": 24, "meta_batch_size": 12, "max_epochs": 2, "patience": 2,
                "meta_weight_decay": 0.0},
    })
    updates = {arm: [] for arm in ARMS}
    real_step = bm.StackedAdamW.step

    def observed_step(opt, grads, active):
        # Observe the real optimizer rather than substituting a test update.
        if "A1" in opt.p:
            arm = "W2" if opt.p["A1"].shape[1] == 1 else "W2f"
        elif "Wf" in opt.p:
            arm = "W2a"
        else:
            return real_step(opt, grads, active)
        assert torch.count_nonzero(opt.wd).item() == 0
        assert all(g is not None and torch.isfinite(g).all() for g in grads), arm
        assert any(torch.count_nonzero(g).item() for g in grads), arm
        before = {k: v.detach().clone() for k, v in opt.p.items()}
        if arm == "W2f":
            assert opt.p["A1"].shape[1:] == (14, 32)
            assert opt.p["A2"].shape[1:] == (32, 1)
            assert sum(v[0].numel() for v in opt.p.values()) == 513
        result = real_step(opt, grads, active)
        delta = max((opt.p[k].detach() - v).abs().max().item() for k, v in before.items())
        assert np.isfinite(delta) and delta > 0.0, (arm, delta)
        updates[arm].append(delta)
        return result

    with patch.object(bm.StackedAdamW, "step", observed_step):
        run_outer_split(d, info, outer=10, cfg=cfg, out_dir=str(out_dir))
    assert all(updates.values()), updates
    assert (out_dir / "separation_checks.txt").read_text().startswith("PASS\n")
    inner = pd.read_csv(out_dir / "inner_validation.csv")
    selection = pd.read_csv(out_dir / "selection.csv")
    assert set(inner.arm) == ARMS and len(inner) == 6
    assert inner.groupby("arm").inner_fold.nunique().eq(2).all()
    assert np.isfinite(inner.best_val_brier).all() and inner.best_val_brier.between(0, 2).all()
    for row in selection.itertuples():
        expected = inner.loc[(inner.arm == row.arm) & (inner.setting == row.setting), "best_val_brier"].mean()
        assert np.isclose(row.mean_val_brier, expected)

    opened = pd.read_csv(out_dir / "outer_test_OPENED.csv").set_index("ensemble")
    yt = d.loc[d.src == 10, "y"].to_numpy()
    outer_scores = {}
    with np.load(out_dir / "outer_test_sealed.npz") as sealed:
        assert set(sealed.files) == {f"mlp|{arm}|-|0" for arm in ARMS}
        for key in sealed.files:
            p = sealed[key]
            assert p.shape == (24, 3) and np.isfinite(p).all(), key
            assert ((p >= 0) & (p <= 1)).all() and np.allclose(p.sum(1), 1.0, atol=1e-6), key
            score = float(brier_rows(p, yt).mean())
            assert 0 <= score <= 2 and np.isclose(score, opened.loc[key, "brier"]), key
            outer_scores[key.split("|")[1]] = score
    for name in ("w2_weights_by_group.csv", "w2_weight_curve.csv"):
        diag = pd.read_csv(out_dir / name)
        assert set(diag.arm) == ARMS and np.isfinite(diag.mean_weight).all(), name
    timing = json.loads((out_dir / "timing.json").read_text())
    assert timing["n_mlp_w2"] == timing["n_mlp_w2f"] == timing["n_mlp_w2a"] == 2
    print("PASS: W2f has 513 parameters; W2/W2f/W2a have finite meta gradients and real optimizer updates "
          "with zero meta weight decay, valid probabilities, diagnostics, and inner/outer Brier scores.")
    print("Meta optimizer steps:", {arm: len(updates[arm]) for arm in sorted(ARMS)})
    print("Mean inner Brier:", inner.groupby("arm").best_val_brier.mean().round(6).to_dict())
    print("Synthetic outer Brier:", {arm: round(outer_scores[arm], 6) for arm in sorted(ARMS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None:
        check_run(args.out)
    else:
        with tempfile.TemporaryDirectory(prefix="selftest_weighters_") as out:
            check_run(Path(out))


if __name__ == "__main__":
    main()
