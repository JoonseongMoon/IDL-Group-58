"""Exploratory N2 error and calibration diagnostic (docs/N2_ERROR_DIAGNOSTIC.md). Trains no model.

Run from the repository root. Reads the sealed MLP outer test predictions of A0, N2, C1(N2) and C2(N2) from the
frozen confirmatory run and writes only to --out.
Usage: python analysis/n2_error_diagnostic.py --data data --freeze freeze.json --runs runs/final_v1 --out runs/n2_error_diag"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleanstudy.config import CLASSES  # noqa: E402
from cleanstudy.data import load_primary, source_table  # noqa: E402
from cleanstudy.metrics import ECE_BINS, brier_rows, logloss_rows  # noqa: E402

ARMS = {"A0": ("A0", "-"), "C1(N2)": ("C1", "N2"), "C2(N2)": ("C2", "N2"), "N2": ("RULE", "N2")}
COLORS = {"A0": "#2a78d6", "C1(N2)": "#1baf7a", "C2(N2)": "#6250d6", "N2": "#eb6834"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
EDGES = np.linspace(0, 1, ECE_BINS + 1)


def ece(conf, hit):
    b = np.clip(np.digitize(conf, EDGES[1:-1]), 0, ECE_BINS - 1)
    tot = 0.0
    for i in range(ECE_BINS):
        m = b == i
        if m.any():
            tot += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--freeze", default="freeze.json")
    ap.add_argument("--runs", default=os.path.join("runs", "final_v1"))
    ap.add_argument("--out", default=os.path.join("runs", "n2_error_diag"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.freeze))
    d, _ = load_primary(a.data)
    st = source_table(d)
    src_of = dict(zip(st.group_id, st.src))
    by_class, conf_rows, cal_rows = [], [], []
    rel = {arm: np.zeros((ECE_BINS, 3)) for arm in ARMS}  # votes, sum confidence, hits
    pooled = {arm: np.zeros(6) for arm in ARMS}  # votes, high confidence, high confidence hits, low true prob, log loss, log loss from low true prob
    for g in fz["confirmatory_sources"]:
        y = d.y.values[d.src.values == src_of[g]]
        z = np.load(os.path.join(a.runs, g, "outer_test_sealed.npz"))
        obs = np.bincount(y, minlength=3) / len(y)
        for arm, (an, rl) in ARMS.items():
            keys = sorted(k for k in z.files if k.startswith(f"mlp|{an}|{rl}|"))
            assert keys, (g, arm)
            runs = []
            for k in keys:
                p = z[k].astype(np.float64)
                pred, top = p.argmax(1), p.max(1)
                hit = (pred == y).astype(float)
                pt = p[np.arange(len(y)), y]
                br, ll = brier_rows(p, y), logloss_rows(p, y)
                r = {"ece": ece(top, hit), "brier": br.mean(), "logloss": ll.mean(), "accuracy": hit.mean(),
                     "share_top_above_0.9": (top > 0.9).mean(),
                     "accuracy_when_top_above_0.9": hit[top > 0.9].mean() if (top > 0.9).any() else np.nan,
                     "share_true_prob_below_0.05": (pt < 0.05).mean(),
                     "logloss_share_from_true_prob_below_0.05": ll[pt < 0.05].sum() / ll.sum()}
                for c in range(3):
                    m = y == c
                    r[f"pred_share_{c}"] = (pred == c).mean()
                    r[f"mean_prob_{c}"] = p[:, c].mean()
                    if m.any():
                        r.update({f"recall_{c}": hit[m].mean(), f"true_prob_{c}": pt[m].mean(),
                                  f"brier_{c}": br[m].mean(), f"logloss_{c}": ll[m].mean()})
                        for c2 in range(3):
                            r[f"conf_{c}_{c2}"] = (pred[m] == c2).mean()
                runs.append(r)
                b = np.clip(np.digitize(top, EDGES[1:-1]), 0, ECE_BINS - 1)
                rel[arm][:, 0] += np.bincount(b, minlength=ECE_BINS)
                rel[arm][:, 1] += np.bincount(b, weights=top, minlength=ECE_BINS)
                rel[arm][:, 2] += np.bincount(b, weights=hit, minlength=ECE_BINS)
            m = pd.DataFrame(runs).mean()  # mean over the arm's runs, columns absent in a source stay absent
            pooled[arm] += np.sum([[len(y), x["share_top_above_0.9"] * len(y),
                                    0 if np.isnan(x["accuracy_when_top_above_0.9"]) else x["accuracy_when_top_above_0.9"] * x["share_top_above_0.9"] * len(y),
                                    x["share_true_prob_below_0.05"] * len(y), x["logloss"] * len(y),
                                    x["logloss_share_from_true_prob_below_0.05"] * x["logloss"] * len(y)] for x in runs], axis=0)
            cal_rows.append({"group_id": g, "arm": arm, **{k: m[k] for k in m.index if k[-2:] not in ("_0", "_1", "_2")}})
            for c in range(3):
                row = {"group_id": g, "arm": arm, "class": CLASSES[c], "observed_share": obs[c],
                       "pred_share": m[f"pred_share_{c}"], "mean_prob": m[f"mean_prob_{c}"]}
                if f"recall_{c}" in m.index:
                    row.update({"recall": m[f"recall_{c}"], "true_class_prob": m[f"true_prob_{c}"],
                                "brier": m[f"brier_{c}"], "logloss": m[f"logloss_{c}"]})
                    for c2 in range(3):
                        conf_rows.append({"group_id": g, "arm": arm, "true": CLASSES[c], "predicted": CLASSES[c2],
                                          "share": m[f"conf_{c}_{c2}"]})
                by_class.append(row)
    bc, cf, cal = pd.DataFrame(by_class), pd.DataFrame(conf_rows), pd.DataFrame(cal_rows)
    order = list(ARMS)
    bcs = bc.groupby(["arm", "class"], sort=False).agg(
        sources_with_class=("recall", "count"), observed_share=("observed_share", "mean"), pred_share=("pred_share", "mean"),
        mean_prob=("mean_prob", "mean"), recall=("recall", "mean"), true_class_prob=("true_class_prob", "mean"),
        brier=("brier", "mean"), logloss=("logloss", "mean")).reset_index()
    cfs = cf.groupby(["arm", "true", "predicted"], sort=False).share.mean().reset_index()
    cals = cal.drop(columns="group_id").groupby("arm", sort=False).mean().reindex(order)
    cals["sources_with_top_above_0.9"] = cal.groupby("arm")["accuracy_when_top_above_0.9"].count().reindex(order)
    for arm in order:  # the same quantities pooled over every vote and run, so large sources weigh more
        n, hc, hch, lp, ll, lll = pooled[arm]
        cals.loc[arm, "pooled_share_top_above_0.9"] = hc / n
        cals.loc[arm, "pooled_accuracy_when_top_above_0.9"] = hch / hc if hc else np.nan
        cals.loc[arm, "pooled_votes_top_above_0.9_per_run"] = hc / (10 if arm.startswith("C") else 3)
        cals.loc[arm, "pooled_share_true_prob_below_0.05"] = lp / n
        cals.loc[arm, "pooled_logloss_share_from_true_prob_below_0.05"] = lll / ll
    cals = cals.reset_index()
    relb = []
    for arm in order:
        n, sc, sh = rel[arm].T
        for i in range(ECE_BINS):
            if n[i] > 0:
                relb.append({"arm": arm, "bin_low": EDGES[i], "bin_high": EDGES[i + 1], "pooled_votes": int(n[i]),
                             "mean_confidence": sc[i] / n[i], "accuracy": sh[i] / n[i]})
    relb = pd.DataFrame(relb)
    bcs.to_csv(os.path.join(a.out, "by_class.csv"), index=False)
    cfs.to_csv(os.path.join(a.out, "confusion.csv"), index=False)
    cals.to_csv(os.path.join(a.out, "calibration.csv"), index=False)
    relb.to_csv(os.path.join(a.out, "reliability_bins.csv"), index=False)
    fig = plot(bcs, cfs, relb, a.out)
    with open(os.path.join(a.out, "n2_error_report.md"), "w") as f:
        f.write("# Exploratory N2 error and calibration diagnostic\n\nDescriptive, no test. Method in docs/N2_ERROR_DIAGNOSTIC.md. "
                "MLP, 37 confirmatory sources. Shares are computed within each source and then averaged over sources, except rows "
                "named pooled, which pool every vote and run. accuracy_when_top_above_0.9 averages only the sources that have such "
                "votes (sources_with_top_above_0.9).\n\n## Calibration and overall\n\n```\n"
                + cals.round(4).T.to_string(header=False) + "\n```\n\n## By true class\n\n```\n" + bcs.round(4).to_string(index=False)
                + "\n```\n\n## Confusion (row normalised within source, then source averaged)\n\n```\n"
                + cfs.pivot_table(index=["arm", "true"], columns="predicted", values="share", sort=False).round(3).to_string()
                + f"\n```\n\n![{os.path.basename(fig)}]({os.path.basename(fig)})\n")
    pd.set_option("display.width", 250)
    print(cals.round(4).T.to_string(header=False))
    print(bcs.round(4).to_string(index=False))
    print(cfs.pivot_table(index=["arm", "true"], columns="predicted", values="share", sort=False).round(3).to_string())


def plot(bcs, cfs, relb, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=200, facecolor=SURFACE)
    x = np.arange(3)
    w = 0.2
    for i, arm in enumerate(ARMS):
        g = bcs[bcs.arm == arm].set_index("class").reindex(CLASSES)
        a1.bar(x + (i - 1.5) * w, g.recall.values, w * 0.9, color=COLORS[arm], label=arm)
        a2.bar(x + (i - 1.5) * w, g.pred_share.values, w * 0.9, color=COLORS[arm])
        r = relb[(relb.arm == arm) & (relb.pooled_votes >= 50)]
        a3.plot(r.mean_confidence, r.accuracy, color=COLORS[arm], linewidth=2, marker="o", markersize=4, label=arm)
    obs = bcs[bcs.arm == "A0"].set_index("class").reindex(CLASSES).observed_share.values
    for xi, o in zip(x, obs):
        a2.hlines(o, xi - 0.42, xi + 0.42, color=INK, linewidth=1.4, linestyles=(0, (4, 2)))
    a2.plot([], [], color=INK, linewidth=1.4, linestyle=(0, (4, 2)), label="observed share")
    a3.plot([0.33, 1], [0.33, 1], color=INK2, linewidth=0.9, linestyle=(0, (2, 2)))
    a3.text(1.0, 0.33, "dotted line: perfect calibration", color=INK2, fontsize=8, ha="right", va="bottom")
    for ax, title, yl in ((a1, "Recall by true preference class", "Share of the class predicted correctly"),
                          (a2, "Which class the model predicts", "Share of test votes (argmax class)")):
        ax.set_xticks(x, CLASSES, color=INK, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        ax.set_ylabel(yl, color=INK2, fontsize=9)
    a3.set_title("Reliability of the top class probability", loc="left", color=INK, fontsize=10.5)
    a3.set_xlabel("Stated confidence (top class probability)", color=INK2, fontsize=9)
    a3.set_ylabel("Observed accuracy, pooled over votes and runs", color=INK2, fontsize=9)
    a3.set_xlim(0.3, 1.02)
    a3.set_ylim(0.3, 1.02)
    for ax in (a1, a2, a3):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    a1.legend(frameon=False, fontsize=8.5, ncol=1, loc="upper left")
    a2.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Exploratory. Where the N2 trained MLP loses on untouched test votes (37 sources, source averaged in the first two panels)",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(out, "n2_error_diagnostic.png")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    main()
